//! LVQ4x8 — two-level locally-adaptive scalar quantization.
//!
//! The high-recall compression pattern behind Intel SVS's `LVQ4x8`, reproduced here as a
//! self-contained, CPU-only, wasm-safe quantizer. It exists to answer a specific measured problem:
//! on a *hostile* embedding distribution (nomic-768) plain [`crate::index::hnsw::Storage::SQ8`]
//! reranking against retained f32 buys the last ~2 points of recall, and nothing cheaper recovered
//! them — until this. See `docs/projects/foxstash/experiments.md` (Phase 1).
//!
//! # The two levels
//!
//! Every vector is centered on the corpus centroid `μ` and then quantized twice, each level with
//! its **own per-vector affine** (`min`, `step`) — the local adaptivity that lets a 4-bit code
//! spend its whole range on one vector's actual spread instead of a corpus-wide bound:
//!
//! * **Stage 1** (4 bits/dim) reconstructs `r₁ ≈ x − μ`. This is the code the graph *walk* ranks
//!   on — coarse but cheap, one nibble per coordinate.
//! * **Stage 2** (8 bits/dim) quantizes the *residual* `e = (x − μ) − r₁` that stage 1 left behind.
//!   This is the code the final candidate pool is *reranked* on. Because it encodes the error of a
//!   code rather than the vector itself, its range is tiny and 8 bits nails it: on nomic-768 the
//!   two-level reconstruction MSE is ~255² smaller than stage 1 alone, so the rerank tracks a true
//!   f32 rerank to within ~0.001 recall — **without retaining any f32**.
//!
//! Distances are *asymmetric*: the query stays full-precision, the database value is the
//! reconstruction. That is the same contract as [`crate::index::hnsw::Storage::SQ8`].
//!
//! # Scope
//!
//! Codes here are stored one value per byte (unpacked). Nibble/byte arena packing is a separate
//! layout concern for the [`crate::index::hnsw::HNSWIndex`] integration; keeping the quantizer
//! unpacked keeps it independently testable — the lesson from this project's quantizer bugs is that
//! a code path buried in the index where "self-retrieval scores 100% on a broken metric" hides
//! defects that a module-level MSE/ranking test catches cheaply.

use serde::{Deserialize, Serialize};

/// A fitted LVQ4x8 codebook. The only corpus-global state is the centroid `μ`; every other
/// parameter is per-vector and lives in the [`Lvq4x8Code`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lvq4x8Quantizer {
    centroid: Vec<f32>,
}

/// One vector's two-level code: a 4-bit primary and an 8-bit residual, each with its own
/// per-vector affine. `code1` values are `0..=15`, `code2` values are `0..=255`; both are stored
/// one-per-byte (unpacked).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lvq4x8Code {
    min1: f32,
    step1: f32,
    min2: f32,
    step2: f32,
    code1: Vec<u8>,
    code2: Vec<u8>,
}

/// Uniform scalar quantization of `v` into `levels` bins over `[min(v), max(v)]`. Returns
/// `(min, step, codes)` where reconstruction is `min + code*step`. A constant vector
/// (`max == min`) yields `step == 0` and all-zero codes — reconstruction is exactly `min`, and the
/// residual it feeds the next stage is the (already exact) centered value, so no NaN and no
/// wasted bits.
fn quantize(v: &[f32], levels: u32) -> (f32, f32, Vec<u8>) {
    debug_assert!(levels >= 2);
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &x in v {
        lo = lo.min(x);
        hi = hi.max(x);
    }
    let span = hi - lo;
    let top = (levels - 1) as f32;
    let step = if span > 0.0 { span / top } else { 0.0 };
    let codes = v
        .iter()
        .map(|&x| {
            if step > 0.0 {
                ((((x - lo) / step) + 0.5).floor().clamp(0.0, top)) as u8
            } else {
                0
            }
        })
        .collect();
    (lo, step, codes)
}

impl Lvq4x8Quantizer {
    /// Fit the codebook: the centroid is the corpus mean. `O(n·dim)`, one pass. Empty input yields
    /// an empty (zero-dim) quantizer — callers gate on [`crate::index::hnsw::HNSWIndex`]'s
    /// `is_trained` before encoding, matching every other [`crate::index::hnsw::Storage`] mode.
    pub fn fit(training: &[Vec<f32>]) -> Self {
        if training.is_empty() {
            return Self {
                centroid: Vec::new(),
            };
        }
        let dim = training[0].len();
        let mut acc = vec![0f64; dim];
        for v in training {
            debug_assert_eq!(v.len(), dim, "ragged training set");
            for (a, &x) in acc.iter_mut().zip(v) {
                *a += x as f64;
            }
        }
        let n = training.len() as f64;
        let centroid = acc.iter().map(|s| (s / n) as f32).collect();
        Self { centroid }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.centroid.len()
    }

    /// Encode one vector into its two-level code.
    pub fn encode(&self, v: &[f32]) -> Lvq4x8Code {
        let dim = self.centroid.len();
        assert_eq!(v.len(), dim, "encode: dim mismatch");
        let r: Vec<f32> = (0..dim).map(|d| v[d] - self.centroid[d]).collect();
        let (min1, step1, code1) = quantize(&r, 16);
        let e: Vec<f32> = (0..dim)
            .map(|d| r[d] - (min1 + code1[d] as f32 * step1))
            .collect();
        let (min2, step2, code2) = quantize(&e, 256);
        Lvq4x8Code {
            min1,
            step1,
            min2,
            step2,
            code1,
            code2,
        }
    }

    /// `d`-th coordinate of the stage-1 reconstruction `μ + r₁` (the walk representation).
    #[inline(always)]
    fn recon1_at(&self, code: &Lvq4x8Code, d: usize) -> f32 {
        self.centroid[d] + code.min1 + code.code1[d] as f32 * code.step1
    }

    /// `d`-th coordinate of the full reconstruction `μ + r₁ + r₂` (the rerank representation).
    #[inline(always)]
    fn recon_full_at(&self, code: &Lvq4x8Code, d: usize) -> f32 {
        self.recon1_at(code, d) + code.min2 + code.code2[d] as f32 * code.step2
    }

    /// Full reconstruction `μ + r₁ + r₂` as a vector (rerank / tests / integration convenience).
    pub fn reconstruct(&self, code: &Lvq4x8Code) -> Vec<f32> {
        (0..self.centroid.len())
            .map(|d| self.recon_full_at(code, d))
            .collect()
    }

    /// Stage-1 reconstruction `μ + r₁` as a vector (walk / tests).
    pub fn reconstruct_stage1(&self, code: &Lvq4x8Code) -> Vec<f32> {
        (0..self.centroid.len())
            .map(|d| self.recon1_at(code, d))
            .collect()
    }

    /// `⟨query, stage-1 reconstruction⟩` — the walk score for cosine/dot metrics. No allocation.
    pub fn walk_dot(&self, query: &[f32], code: &Lvq4x8Code) -> f32 {
        (0..self.centroid.len())
            .map(|d| query[d] * self.recon1_at(code, d))
            .sum()
    }

    /// `‖query − stage-1 reconstruction‖²` — the walk score for L2. No allocation.
    pub fn walk_l2_sq(&self, query: &[f32], code: &Lvq4x8Code) -> f32 {
        (0..self.centroid.len())
            .map(|d| {
                let diff = query[d] - self.recon1_at(code, d);
                diff * diff
            })
            .sum()
    }

    /// `⟨query, full reconstruction⟩` — the rerank score for cosine/dot metrics. No allocation.
    pub fn rerank_dot(&self, query: &[f32], code: &Lvq4x8Code) -> f32 {
        (0..self.centroid.len())
            .map(|d| query[d] * self.recon_full_at(code, d))
            .sum()
    }

    /// `‖query − full reconstruction‖²` — the rerank score for L2. No allocation.
    pub fn rerank_l2_sq(&self, query: &[f32], code: &Lvq4x8Code) -> f32 {
        (0..self.centroid.len())
            .map(|d| {
                let diff = query[d] - self.recon_full_at(code, d);
                diff * diff
            })
            .sum()
    }

    /// Precompute the per-query constants for [`Self::fused_rerank_dot`]. The centroid is shared by
    /// every vector, so `⟨q, μ⟩` and `Σ q` are query-global — computed once, reused across all node
    /// visits instead of being folded into each per-node dot.
    pub fn prepare_fused(&self, query: &[f32]) -> FusedQuery {
        FusedQuery {
            q_dot_centroid: query.iter().zip(&self.centroid).map(|(&q, &c)| q * c).sum(),
            q_sum: query.iter().sum(),
        }
    }

    /// `⟨query, full reconstruction⟩` via the decomposition
    /// `⟨q,μ⟩ + (min1+min2)·Σq + step1·⟨q,code1⟩ + step2·⟨q,code2⟩`.
    ///
    /// The two integer-code dots are the ONLY per-node work and run through the SIMD
    /// [`byte_uint_dot_simd`](crate::vector::simd::byte_uint_dot_simd) kernel; everything else is
    /// O(1). Numerically equal to [`Self::rerank_dot`] (`fused_matches_naive` guards it). This is
    /// the hot kernel the arena-packed layout will call — the per-vector affine folds out of the
    /// sum, so the vectorized part touches only the raw codes.
    pub fn fused_rerank_dot(&self, query: &[f32], prep: &FusedQuery, code: &Lvq4x8Code) -> f32 {
        self.fused_rerank_dot_raw(
            query,
            prep,
            code.min1,
            code.step1,
            code.min2,
            code.step2,
            &code.code1,
            &code.code2,
        )
    }

    /// Same fused decomposition as [`Self::fused_rerank_dot`], but taking the per-vector affine and
    /// the two (unpacked, one-per-byte) code slices directly — so a flat/arena-packed layout can
    /// call it on a `&[u8]` view of a node's block with no per-visit [`Lvq4x8Code`] allocation.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_rerank_dot_raw(
        &self,
        query: &[f32],
        prep: &FusedQuery,
        min1: f32,
        step1: f32,
        min2: f32,
        step2: f32,
        code1: &[u8],
        code2: &[u8],
    ) -> f32 {
        let d1 = crate::vector::simd::byte_uint_dot_simd(query, code1);
        let d2 = crate::vector::simd::byte_uint_dot_simd(query, code2);
        prep.q_dot_centroid + (min1 + min2) * prep.q_sum + step1 * d1 + step2 * d2
    }

    /// `‖query − full reconstruction‖²` from raw slices (the L2 sibling of
    /// [`Self::fused_rerank_dot_raw`], for a flat/arena-packed caller). No SIMD fast path — L2 is
    /// not the neural-embedding hot metric, and this keeps the mode correct under `L2` without a
    /// second kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn rerank_l2_sq_raw(
        &self,
        query: &[f32],
        min1: f32,
        step1: f32,
        min2: f32,
        step2: f32,
        code1: &[u8],
        code2: &[u8],
    ) -> f32 {
        (0..self.centroid.len())
            .map(|d| {
                let recon = self.centroid[d]
                    + min1
                    + code1[d] as f32 * step1
                    + min2
                    + code2[d] as f32 * step2;
                let diff = query[d] - recon;
                diff * diff
            })
            .sum()
    }
}

impl Lvq4x8Code {
    /// The per-vector affine `(min1, step1, min2, step2)` — for a flat/arena packer that lays the
    /// code out itself. The byte layout lives with the packer (one source of truth), not here.
    #[inline]
    pub fn affine(&self) -> (f32, f32, f32, f32) {
        (self.min1, self.step1, self.min2, self.step2)
    }
    /// The 4-bit primary codes, one value (`0..=15`) per byte.
    #[inline]
    pub fn code1(&self) -> &[u8] {
        &self.code1
    }
    /// The 8-bit residual codes, one value per byte.
    #[inline]
    pub fn code2(&self) -> &[u8] {
        &self.code2
    }
}

/// Per-query constants for [`Lvq4x8Quantizer::fused_rerank_dot`] — `⟨q, μ⟩` and `Σ q`, both
/// query-global because the centroid is shared across the corpus.
#[derive(Debug, Clone, Copy)]
pub struct FusedQuery {
    q_dot_centroid: f32,
    q_sum: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random vectors — no `rand` dependency, reproducible across runs so a
    /// recall/MSE regression is a real signal, not seed noise.
    fn synth(n: usize, dim: usize) -> Vec<Vec<f32>> {
        let mut state: u64 = 0x9E3779B97F4A7C15;
        let mut next = || {
            // splitmix64
            state = state.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z = z ^ (z >> 31);
            (z >> 40) as f32 / (1u64 << 24) as f32 - 0.5 // ~U(-0.5, 0.5)
        };
        (0..n)
            .map(|i| {
                // a shifting bias per vector so the corpus has real structure (a centroid worth
                // subtracting), not just zero-mean noise.
                let bias = (i as f32 / n as f32) - 0.5;
                (0..dim).map(|_| next() + bias * 0.3).collect()
            })
            .collect()
    }

    fn mse(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| ((x - y) as f64).powi(2))
            .sum::<f64>()
            / a.len() as f64
    }

    #[test]
    fn centroid_is_mean() {
        let data = vec![vec![0.0, 2.0], vec![2.0, 4.0], vec![4.0, 6.0]];
        let q = Lvq4x8Quantizer::fit(&data);
        assert!((q.centroid[0] - 2.0).abs() < 1e-6);
        assert!((q.centroid[1] - 4.0).abs() < 1e-6);
    }

    #[test]
    fn empty_fit_is_zero_dim() {
        let q = Lvq4x8Quantizer::fit(&[]);
        assert_eq!(q.dim(), 0);
    }

    #[test]
    fn residual_shrinks_error_hard() {
        // The load-bearing property: the 8-bit residual must cut what the 4-bit stage leaves by a
        // large factor (~255² in theory). This is the mechanism behind Phase 1's result; if this
        // ratio collapses, the rerank claim is void.
        let data = synth(500, 128);
        let q = Lvq4x8Quantizer::fit(&data);
        let (mut mse1, mut mse2) = (0f64, 0f64);
        for v in &data {
            let c = q.encode(v);
            mse1 += mse(v, &q.reconstruct_stage1(&c));
            mse2 += mse(v, &q.reconstruct(&c));
        }
        // Conservative: theory says ~65000x; assert a large floor so noise can't pass a broken
        // residual. (Measured on this synthetic set: >10000x.)
        assert!(
            mse1 / mse2.max(1e-30) > 1000.0,
            "residual barely helped: stage1 MSE {mse1:.3e}, full MSE {mse2:.3e}"
        );
    }

    #[test]
    fn reconstruction_bounded_by_step() {
        // Each coordinate's error must be within half a stage-2 step — the guarantee of uniform
        // quantization. Catches an off-by-one in the code/step arithmetic.
        let data = synth(64, 96);
        let q = Lvq4x8Quantizer::fit(&data);
        for v in &data {
            let c = q.encode(v);
            let full = q.reconstruct(&c);
            for d in 0..v.len() {
                assert!(
                    (v[d] - full[d]).abs() <= c.step2 * 0.5 + 1e-4,
                    "coord {d} error {} exceeds half-step {}",
                    (v[d] - full[d]).abs(),
                    c.step2 * 0.5
                );
            }
        }
    }

    #[test]
    fn no_alloc_distance_matches_reference() {
        // Two implementations of one idea must agree: the no-alloc walk/rerank dots vs. the naive
        // reconstruct-then-dot. A divergence here is exactly the class of bug the project's lessons
        // warn about (tested copy ≠ shipped copy).
        let data = synth(50, 64);
        let q = Lvq4x8Quantizer::fit(&data);
        let query: Vec<f32> = synth(1, 64).pop().unwrap();
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let l2 = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>();
        for v in &data {
            let c = q.encode(v);
            let (s1, full) = (q.reconstruct_stage1(&c), q.reconstruct(&c));
            assert!((q.walk_dot(&query, &c) - dot(&query, &s1)).abs() < 1e-3);
            assert!((q.rerank_dot(&query, &c) - dot(&query, &full)).abs() < 1e-3);
            assert!((q.walk_l2_sq(&query, &c) - l2(&query, &s1)).abs() < 1e-3);
            assert!((q.rerank_l2_sq(&query, &c) - l2(&query, &full)).abs() < 1e-3);
        }
    }

    #[test]
    fn full_rerank_ranks_like_exact() {
        // The recall claim in miniature: ranking a candidate set by the full LVQ4x8 reconstruction
        // must closely match ranking by the true vectors. Top-10 overlap should be near-perfect.
        let data = synth(400, 128);
        let q = Lvq4x8Quantizer::fit(&data);
        let codes: Vec<_> = data.iter().map(|v| q.encode(v)).collect();
        let mut overlap = 0usize;
        let queries = synth(20, 128);
        for query in &queries {
            let dot = |b: &[f32]| query.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
            let mut exact: Vec<(usize, f32)> =
                data.iter().enumerate().map(|(i, v)| (i, dot(v))).collect();
            let mut lvq: Vec<(usize, f32)> = codes
                .iter()
                .enumerate()
                .map(|(i, c)| (i, q.rerank_dot(query, c)))
                .collect();
            exact.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            lvq.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let top: std::collections::HashSet<usize> =
                exact.iter().take(10).map(|(i, _)| *i).collect();
            overlap += lvq.iter().take(10).filter(|(i, _)| top.contains(i)).count();
        }
        // 20 queries × 10 = 200 slots; near-perfect reconstruction ⇒ near-perfect agreement.
        assert!(overlap >= 198, "top-10 overlap only {overlap}/200");
    }

    #[test]
    fn constant_vector_is_finite() {
        let data = vec![vec![0.3f32; 32]];
        let q = Lvq4x8Quantizer::fit(&data);
        let c = q.encode(&vec![0.3f32; 32]);
        assert!(q.reconstruct(&c).iter().all(|x| x.is_finite()));
        assert!(q.rerank_dot(&vec![1.0; 32], &c).is_finite());
    }

    #[test]
    fn fused_matches_naive() {
        // The fused decomposition (per-query ⟨q,μ⟩ + Σq, per-node two integer dots via the SIMD
        // kernel) must equal the naive per-dim rerank_dot. This is the correctness gate the future
        // arena-packed hot path rests on — two implementations of one number that must agree.
        let data = synth(300, 768); // 768-d exercises the AVX-512 32-wide path + tail
        let q = Lvq4x8Quantizer::fit(&data);
        for query in synth(15, 768).iter() {
            let prep = q.prepare_fused(query);
            for v in &data {
                let c = q.encode(v);
                let fused = q.fused_rerank_dot(query, &prep, &c);
                let naive = q.rerank_dot(query, &c);
                // Combined abs+rel bound: f32 reassociation over 768 cancelling terms leaves
                // ~1e-5 noise, while any real decomposition error (dropped Σq term, swapped step,
                // wrong sign) is O(1e-2)+ — this sits safely between the two.
                assert!(
                    (fused - naive).abs() <= 1e-3 + 1e-4 * naive.abs(),
                    "fused {fused} vs naive {naive}"
                );
            }
        }
    }
}
