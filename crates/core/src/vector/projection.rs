//! PCA projection — the *dimension* axis of vector compression.
//!
//! Every other compressor here shrinks **bits per dimension** (SQ8, TurboRabit, Warren's residual).
//! This shrinks the **number of dimensions**: a learned linear map `768 → d'` that keeps the
//! directions carrying the ranking signal and drops the rest. The two axes multiply —
//! `bytes/vector = dims × bits/dim` — so projection composes with any [`Storage`] mode.
//!
//! `ns/dist` scales near-linearly with bytes-per-vector on this workload (bandwidth-bound), so a
//! smaller `d'` genuinely cuts the *per-distance* cost, and a plain PCA preserves brute-force
//! pool-recall to `d'=384` on coco/nomic (0.9981, vs 0.9867 at 256).
//!
//! ⚠️ **How the graph is built matters more than the projection itself.** Two experiments:
//!
//! - `projection_graph` — graph built *in* projected space (bad edges + fuzzy walk): navigates
//!   badly, needs a huge pool, **~1.8× slower** than plain 768-d f32 at matched recall. Dead.
//! - `lean_warren` — graph built on **full** distances, only *walked* with projected distances
//!   (good edges, cheap walk): navigation survives (dist/query comparable to the full walk), and it
//!   comes in **~8–13% faster** on coco at matched recall. The projection never killed navigation;
//!   bad edges did.
//!
//! So the payoff is real but modest on coco (768→384 is only 2×), and it *scales with dimension* —
//! larger on 1536-d embeddings (4× reduction). Realising it needs an arena that stores the projected
//! vector for the walk while retaining a full-dim rerank representation (Warren's residual) — the
//! "lean-warren" mode. Until that lands, `PcaProjection` is a validated **component**, not a mode.
//!
//! # The MIPS-preserving detail
//!
//! For a fixed query, `⟨q, x⟩ = ⟨q, μ⟩ + ⟨q, x−μ⟩` and the first term is constant across `x`, so
//! ranking by `⟨q, x⟩` ≡ ranking by `⟨q, x−μ⟩`. Hence the **base is centred, the query is not**:
//! `project_base(x) = Pᵀ(x−μ)`, `project_query(q) = Pᵀq`, and `⟨project_query(q), project_base(x)⟩
//! = ⟨q, PPᵀ(x−μ)⟩` — the rank-`d'` approximation of the true inner product. Centring the query
//! too injects a `⟨μ,·⟩` cross-term that scrambles the order (found the hard way in the probe).
//!
//! # Fit: randomized SVD, no LAPACK
//!
//! foxstash is minimal-dependency and must compile to wasm, which rules out `ndarray-linalg`/LAPACK.
//! The top-`d'` eigenvectors of the sample covariance `C = AᵀA/n` come from a randomized range
//! finder with subspace (power) iteration (Halko, Martinsson & Tropp 2011) plus a small Jacobi
//! eigensolver on the projected `ℓ×ℓ` matrix — all dense `f32` loops, wasm-clean.

use serde::{Deserialize, Serialize};

/// A fitted PCA projection `768 → d'`: the corpus mean and the `dim × dim'` matrix `P` whose
/// columns are the top-`d'` principal directions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PcaProjection {
    dim: usize,
    dim_proj: usize,
    mean: Vec<f32>,
    /// Row-major `dim × dim_proj`: `matrix[i*dim_proj + j]` is coord `i` of principal direction `j`.
    matrix: Vec<f32>,
}

impl PcaProjection {
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }
    #[inline]
    pub fn dim_proj(&self) -> usize {
        self.dim_proj
    }

    /// Fit from a training sample. `dim_proj` must be `< dim` to do anything useful.
    ///
    /// Deterministic given `(sample, dim_proj, seed)`. A few thousand rows is plenty — PCA needs
    /// the covariance, not the whole corpus; callers pass a stride sample.
    pub fn fit(sample: &[Vec<f32>], dim_proj: usize, seed: u64) -> Self {
        assert!(!sample.is_empty(), "PcaProjection::fit on empty sample");
        let dim = sample[0].len();
        assert!(
            dim_proj >= 1 && dim_proj <= dim,
            "dim_proj {dim_proj} out of 1..={dim}"
        );

        let n = sample.len();
        let mut mean = vec![0f64; dim];
        for v in sample {
            for (m, &x) in mean.iter_mut().zip(v) {
                *m += x as f64;
            }
        }
        for m in &mut mean {
            *m /= n as f64;
        }
        let mean: Vec<f32> = mean.iter().map(|&m| m as f32).collect();

        // C = Aᵀ A / n  (dim × dim symmetric PSD), A = centred sample. Built explicitly: dim is
        // ~768, so C is ~2.4 MB and this is one matmul at build time.
        let mut cov = vec![0f32; dim * dim];
        let mut row = vec![0f32; dim];
        for v in sample {
            for d in 0..dim {
                row[d] = v[d] - mean[d];
            }
            // symmetric rank-1 update of the upper triangle
            for i in 0..dim {
                let ri = row[i];
                if ri == 0.0 {
                    continue;
                }
                let base = i * dim;
                for j in i..dim {
                    cov[base + j] += ri * row[j];
                }
            }
        }
        let inv_n = 1.0 / n as f32;
        for i in 0..dim {
            for j in i..dim {
                let v = cov[i * dim + j] * inv_n;
                cov[i * dim + j] = v;
                cov[j * dim + i] = v; // mirror to full symmetric
            }
        }

        let matrix = top_eigenvectors(&cov, dim, dim_proj, seed);
        Self {
            dim,
            dim_proj,
            mean,
            matrix,
        }
    }

    /// `Pᵀ(x − μ)` — the base/database projection (centred).
    pub fn project_base(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.dim);
        let mut out = vec![0f32; self.dim_proj];
        for i in 0..self.dim {
            let xi = x[i] - self.mean[i];
            if xi == 0.0 {
                continue;
            }
            let base = i * self.dim_proj;
            for j in 0..self.dim_proj {
                out[j] += xi * self.matrix[base + j];
            }
        }
        out
    }

    /// `Pᵀq` — the query projection (NOT centred; see the module note).
    pub fn project_query(&self, q: &[f32]) -> Vec<f32> {
        debug_assert_eq!(q.len(), self.dim);
        let mut out = vec![0f32; self.dim_proj];
        for i in 0..self.dim {
            let qi = q[i];
            if qi == 0.0 {
                continue;
            }
            let base = i * self.dim_proj;
            for j in 0..self.dim_proj {
                out[j] += qi * self.matrix[base + j];
            }
        }
        out
    }
}

// ── randomized SVD internals (dense f32, wasm-clean) ────────────────────────────────────────────

/// Top-`k` eigenvectors of a symmetric PSD `dim×dim` matrix `c` (row-major), as a `dim×k` row-major
/// matrix. Randomized range finder + 4 subspace iterations + Jacobi on the small projected matrix.
fn top_eigenvectors(c: &[f32], dim: usize, k: usize, seed: u64) -> Vec<f32> {
    let l = (k + 10).min(dim); // oversample for accuracy
    let mut rng = SplitMix64::new(seed);
    // Q0: dim × l Gaussian, then Y = C Q; subspace iteration Y = C (orth(Y)).
    let mut q: Vec<f32> = (0..dim * l).map(|_| rng.next_gaussian()).collect();
    for _ in 0..5 {
        let y = mat_mul_sym(c, &q, dim, l);
        q = orthonormalize(&y, dim, l);
    }
    // B = Qᵀ C Q  (l × l)
    let cq = mat_mul_sym(c, &q, dim, l); // dim × l
    let mut b = vec![0f32; l * l];
    for a in 0..l {
        for bcol in a..l {
            let mut s = 0f32;
            for i in 0..dim {
                s += q[i * l + a] * cq[i * l + bcol];
            }
            b[a * l + bcol] = s;
            b[bcol * l + a] = s;
        }
    }
    let (evals, evecs) = jacobi_eigen(&b, l); // evecs: l × l row-major, column e = eigvec e
                                              // indices of the top-k eigenvalues
    let mut order: Vec<usize> = (0..l).collect();
    order.sort_unstable_by(|&i, &j| evals[j].total_cmp(&evals[i]));
    // P = Q · (top-k eigvecs of B) → dim × k
    let mut p = vec![0f32; dim * k];
    for i in 0..dim {
        for (jout, &e) in order.iter().take(k).enumerate() {
            let mut s = 0f32;
            for a in 0..l {
                s += q[i * l + a] * evecs[a * l + e];
            }
            p[i * k + jout] = s;
        }
    }
    p
}

/// `C · M` for symmetric `dim×dim` `c` and `dim×cols` `m` (both row-major) → `dim×cols`.
fn mat_mul_sym(c: &[f32], m: &[f32], dim: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; dim * cols];
    for i in 0..dim {
        let crow = &c[i * dim..(i + 1) * dim];
        let orow = &mut out[i * cols..(i + 1) * cols];
        for kk in 0..dim {
            let cik = crow[kk];
            if cik == 0.0 {
                continue;
            }
            let mrow = &m[kk * cols..(kk + 1) * cols];
            for j in 0..cols {
                orow[j] += cik * mrow[j];
            }
        }
    }
    out
}

/// Orthonormalize the columns of a `dim×cols` row-major matrix (modified Gram–Schmidt).
fn orthonormalize(a: &[f32], dim: usize, cols: usize) -> Vec<f32> {
    let mut q = a.to_vec();
    for j in 0..cols {
        // subtract projections onto earlier columns
        for prev in 0..j {
            let mut dot = 0f32;
            for i in 0..dim {
                dot += q[i * cols + j] * q[i * cols + prev];
            }
            for i in 0..dim {
                q[i * cols + j] -= dot * q[i * cols + prev];
            }
        }
        let mut norm = 0f32;
        for i in 0..dim {
            norm += q[i * cols + j] * q[i * cols + j];
        }
        norm = norm.sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for i in 0..dim {
                q[i * cols + j] *= inv;
            }
        }
    }
    q
}

/// Jacobi eigensolver for a symmetric `n×n` row-major matrix. Returns `(eigenvalues, eigenvectors)`
/// where `eigenvectors[i*n + e]` is coord `i` of eigenvector `e`. `n` is small (≈ k+10) here.
fn jacobi_eigen(a: &[f32], n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut a: Vec<f64> = a.iter().map(|&x| x as f64).collect();
    let mut v = vec![0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..100 {
        let mut off = 0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if off < 1e-18 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-20 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let theta = 0.5 * (aqq - app) / apq;
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let ct = 1.0 / (t * t + 1.0).sqrt();
                let st = t * ct;
                for i in 0..n {
                    let aip = a[i * n + p];
                    let aiq = a[i * n + q];
                    a[i * n + p] = ct * aip - st * aiq;
                    a[i * n + q] = st * aip + ct * aiq;
                }
                for i in 0..n {
                    let api = a[p * n + i];
                    let aqi = a[q * n + i];
                    a[p * n + i] = ct * api - st * aqi;
                    a[q * n + i] = st * api + ct * aqi;
                }
                for i in 0..n {
                    let vip = v[i * n + p];
                    let viq = v[i * n + q];
                    v[i * n + p] = ct * vip - st * viq;
                    v[i * n + q] = st * vip + ct * viq;
                }
            }
        }
    }
    let evals: Vec<f32> = (0..n).map(|i| a[i * n + i] as f32).collect();
    let evecs: Vec<f32> = v.iter().map(|&x| x as f32).collect();
    (evals, evecs)
}

/// splitmix64 → standard normal via Box–Muller. Deterministic, no `rand` dependency in the hot fit.
struct SplitMix64 {
    state: u64,
    spare: Option<f32>,
}
impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E3779B97F4A7C15),
            spare: None,
        }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn next_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn next_gaussian(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_unit().max(1e-12);
        let u2 = self.next_unit();
        let r = (-2.0 * u1.ln()).sqrt();
        let (s, c) = (2.0 * std::f64::consts::PI * u2).sin_cos();
        self.spare = Some((r * s) as f32);
        (r * c) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic synthetic vectors with a KNOWN low-rank structure: signal in the first
    /// `rank` coordinates (large variance), noise everywhere. PCA must recover the signal subspace.
    fn synth(n: usize, dim: usize, rank: usize) -> Vec<Vec<f32>> {
        let mut rng = SplitMix64::new(7);
        (0..n)
            .map(|_| {
                (0..dim)
                    .map(|d| {
                        let scale = if d < rank { 10.0 } else { 0.1 };
                        rng.next_gaussian() * scale
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn recovers_the_high_variance_subspace() {
        // Signal lives in the first 4 axis-aligned coordinates. The top-4 PCA directions should
        // span exactly those, so projecting keeps ~all the signal energy and drops the noise.
        let data = synth(2000, 32, 4);
        let pca = PcaProjection::fit(&data, 4, 1);
        // For an axis-aligned signal, each recovered direction should concentrate its mass in the
        // first 4 coords. Sum of squared loadings on coords 0..4 across the 4 directions ≈ 4.
        let mut signal_energy = 0f32;
        for j in 0..4 {
            for i in 0..4 {
                let l = pca.matrix[i * 4 + j];
                signal_energy += l * l;
            }
        }
        assert!(
            signal_energy > 3.8,
            "recovered subspace missed the signal: {signal_energy:.3}"
        );
    }

    #[test]
    fn projection_preserves_inner_product_ranking() {
        // The property the search relies on: ⟨project_query(q), project_base(x)⟩ ranks candidates
        // the same way ⟨q, x⟩ does, when the data is genuinely low-rank.
        let data = synth(1500, 48, 6);
        let pca = PcaProjection::fit(&data, 6, 2);
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let mut agree = 0usize;
        let total = 40usize;
        for qi in 0..total {
            let q = &data[qi];
            let qp = pca.project_query(q);
            // true nearest (max dot) vs projected nearest, over a candidate slice
            let cands = &data[100..400];
            let true_best = cands
                .iter()
                .enumerate()
                .max_by(|a, b| dot(q, a.1).total_cmp(&dot(q, b.1)))
                .unwrap()
                .0;
            let proj_best = cands
                .iter()
                .enumerate()
                .max_by(|a, b| {
                    dot(&qp, &pca.project_base(a.1)).total_cmp(&dot(&qp, &pca.project_base(b.1)))
                })
                .unwrap()
                .0;
            if true_best == proj_best {
                agree += 1;
            }
        }
        assert!(
            agree >= 36,
            "projected ranking disagreed too often: {agree}/{total}"
        );
    }

    #[test]
    fn query_centering_would_break_ranking() {
        // Guards the module's central subtlety: centring the QUERY (not just the base) injects a
        // ⟨μ,·⟩ term. With a large mean offset, the centred-query variant should rank worse.
        let mut data = synth(1500, 48, 6);
        for v in &mut data {
            for (d, x) in v.iter_mut().enumerate() {
                *x += 5.0 + d as f32 * 0.1; // big shared offset → large ‖μ‖
            }
        }
        let pca = PcaProjection::fit(&data, 8, 3);
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let (mut ok_correct, mut ok_centred) = (0usize, 0usize);
        for qi in 0..40 {
            let q = &data[qi];
            let cands = &data[100..400];
            let true_best = cands
                .iter()
                .enumerate()
                .max_by(|a, b| dot(q, a.1).total_cmp(&dot(q, b.1)))
                .unwrap()
                .0;
            // correct: query uncentred
            let qp = pca.project_query(q);
            let c1 = cands
                .iter()
                .enumerate()
                .max_by(|a, b| {
                    dot(&qp, &pca.project_base(a.1)).total_cmp(&dot(&qp, &pca.project_base(b.1)))
                })
                .unwrap()
                .0;
            // wrong: query centred like the base
            let qc: Vec<f32> = q.iter().zip(&pca.mean).map(|(x, m)| x - m).collect();
            let qpc = pca.project_query(&qc);
            let c2 = cands
                .iter()
                .enumerate()
                .max_by(|a, b| {
                    dot(&qpc, &pca.project_base(a.1)).total_cmp(&dot(&qpc, &pca.project_base(b.1)))
                })
                .unwrap()
                .0;
            ok_correct += (c1 == true_best) as usize;
            ok_centred += (c2 == true_best) as usize;
        }
        assert!(
            ok_correct > ok_centred,
            "uncentred query should rank better than centred: {ok_correct} vs {ok_centred}"
        );
    }
}
