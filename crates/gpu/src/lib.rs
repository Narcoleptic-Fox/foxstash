//! `GpuFlatIndex` — an optional, portable GPU brute-force index for foxstash.
//!
//! The graph stays on the CPU (`HNSWIndex`); this is the *flat* companion for the regime where a GPU
//! flat scan beats the CPU graph — small-to-medium corpora (Phase 0: ~30k f32 / ~60–70k SQ8 on an
//! RX 6600; higher on bigger GPUs). Built on [CubeCL], so it runs on CUDA, ROCm, Vulkan, Metal and
//! **WebGPU (browser)** from one codebase. Nothing here touches `foxstash-core`'s wasm/embeddable core.
//!
//! Phase 1a: SQ8 codes, scanned coalesced on the GPU (per-query bandwidth-bound), exact-ish ranking
//! (8-bit ⇒ ~0.97 recall with no rerank — a flat scan has no navigation loss, only quant error).
//! Codes are packed 4-per-`u32` because WGSL/WebGPU has no `u8` element type.
//!
//! [CubeCL]: https://github.com/tracel-ai/cubecl

use cubecl::prelude::*;
use foxstash_core::SearchResult;

type Rt = cubecl::wgpu::WgpuRuntime;
type Client = ComputeClient<Rt>;

/// Coalesced SQ8 scan. `corpus_w`: `[dim][n/4]` u32, 4 codes per word along `i` (so adjacent threads
/// read the same word). `query_t`: `[dim][b]` **pre-scaled** (`q[d]·scale[d]`) — the per-query `Σ q·min`
/// constant is dropped because it shifts every score equally and cannot change the top-k ranking.
#[cube(launch_unchecked)]
fn scan_sq8(
    query_t: &Array<f32>,
    corpus_w: &Array<u32>,
    out: &mut Array<f32>,
    #[comptime] n: u32,
    #[comptime] b: u32,
    #[comptime] dim: u32,
) {
    let pos = ABSOLUTE_POS;
    if pos < out.len() {
        let (nn, bb, dd) = (n as usize, b as usize, dim as usize);
        let (q, i) = (pos / nn, pos % nn);
        let nw = nn / 4usize;
        let wi = i / 4usize;
        let sh = ((i % 4usize) as u32) * 8u32;
        let mut s = 0.0f32;
        for d in 0..dd {
            let word = corpus_w[d * nw + wi];
            let c = (word >> sh) & 255u32;
            s += query_t[d * bb + q] * c as f32;
        }
        out[pos] = s;
    }
}


/// On-device top-k, parallel: `T` workers per query each keep a local top-k over a **disjoint** chunk
/// of the `n` distances (so no index overlap), writing their partial into their own slice — no shared
/// memory, no barriers. A cheap merge then reduces the `T*k` partials to the final `k`. Only `b*k`
/// comes back, not the `b*n` matrix (Phase 0's download bottleneck), and the heavy scan is now
/// `b*T`-way parallel instead of `b`-way.
const TOPK_WORKERS: u32 = 256;

#[cube(launch_unchecked)]
fn topk_partial(
    dists: &Array<f32>,
    ps: &mut Array<f32>,
    pi: &mut Array<u32>,
    #[comptime] n: u32,
    #[comptime] b: u32,
    #[comptime] t: u32,
    #[comptime] k: u32,
) {
    let pos = ABSOLUTE_POS; // 0..b*t
    if pos < (b * t) as usize {
        let (nn, tt, kk) = (n as usize, t as usize, k as usize);
        let q = pos / tt;
        let tid = pos % tt;
        let chunk = (nn + tt - 1) / tt;
        let start = tid * chunk;
        let base = pos * kk; // = (q*t + tid)*k
        for j in 0..kk {
            ps[base + j] = -3.0e38f32;
            pi[base + j] = 0u32;
        }
        for c in 0..chunk {
            let i = start + c;
            if i < nn {
                let d = dists[q * nn + i];
                let mut minj = 0usize;
                let mut minv = ps[base];
                for j in 1..kk {
                    if ps[base + j] < minv {
                        minv = ps[base + j];
                        minj = j;
                    }
                }
                if d > minv {
                    ps[base + minj] = d;
                    pi[base + minj] = i as u32;
                }
            }
        }
    }
}

#[cube(launch_unchecked)]
fn topk_merge(
    ps: &Array<f32>,
    pi: &Array<u32>,
    out_score: &mut Array<f32>,
    out_idx: &mut Array<u32>,
    #[comptime] b: u32,
    #[comptime] t: u32,
    #[comptime] k: u32,
) {
    let q = ABSOLUTE_POS; // 0..b
    if q < b as usize {
        let (tt, kk) = (t as usize, k as usize);
        let obase = q * kk;
        for j in 0..kk {
            out_score[obase + j] = -3.0e38f32;
            out_idx[obase + j] = 0u32;
        }
        let m = tt * kk;
        let pbase = q * m;
        for c in 0..m {
            let d = ps[pbase + c];
            let mut minj = 0usize;
            let mut minv = out_score[obase];
            for j in 1..kk {
                if out_score[obase + j] < minv {
                    minv = out_score[obase + j];
                    minj = j;
                }
            }
            if d > minv {
                out_score[obase + minj] = d;
                out_idx[obase + minj] = pi[pbase + c];
            }
        }
    }
}

/// A GPU-resident SQ8 flat index. Build once (uploads packed codes); query with a coalesced scan.
pub struct GpuFlatIndex {
    client: Client,
    corpus_w: cubecl::server::Handle,
    scale: Vec<f32>,
    ids: Vec<String>,
    n: usize,
    dim: usize,
}

impl GpuFlatIndex {
    /// Build from unit-scale-agnostic vectors + their ids. Fits per-dimension SQ8 (`min`/`scale`),
    /// quantizes, packs 4 codes/`u32` transposed to `[dim][n/4]`, and uploads to the device.
    ///
    /// `n` is padded up to a multiple of 4 (the packing granularity) with zero-code rows that score
    /// `0` and never win a top-k slot on real data.
    pub fn build(vecs: &[Vec<f32>], ids: Vec<String>) -> Self {
        assert!(!vecs.is_empty(), "empty corpus");
        let dim = vecs[0].len();
        let n_real = vecs.len();
        let n = n_real.div_ceil(4) * 4; // pad to multiple of 4

        // per-dim min/scale over the real vectors
        let mut lo = vec![f32::INFINITY; dim];
        let mut hi = vec![f32::NEG_INFINITY; dim];
        for v in vecs {
            for d in 0..dim {
                lo[d] = lo[d].min(v[d]);
                hi[d] = hi[d].max(v[d]);
            }
        }
        let scale: Vec<f32> = (0..dim).map(|d| ((hi[d] - lo[d]) / 255.0).max(1e-12)).collect();

        // pack: corpus_w[d * (n/4) + i/4], byte (i%4) = code(i, d). padded rows -> code 0.
        let nw = n / 4;
        let mut cw = vec![0u32; dim * nw];
        for (i, v) in vecs.iter().enumerate() {
            for d in 0..dim {
                let code = (((v[d] - lo[d]) / scale[d]).round().clamp(0.0, 255.0)) as u32;
                cw[d * nw + i / 4] |= code << (8 * (i % 4) as u32);
            }
        }

        let client = Rt::client(&Default::default());
        let corpus_w = client.create(cubecl::bytes::Bytes::from_elems(cw));
        Self { client, corpus_w, scale, ids, n, dim }
    }

    /// Nearest `k` to a single query (ranked by the SQ8 approximate similarity).
    pub fn search(&self, query: &[f32], k: usize) -> Vec<SearchResult> {
        self.search_batch(std::slice::from_ref(&query.to_vec()), k)
            .pop()
            .unwrap_or_default()
    }

    /// Nearest `k` for many queries. Scans on the GPU; selects top-`k` per query.
    pub fn search_batch(&self, queries: &[Vec<f32>], k: usize) -> Vec<Vec<SearchResult>> {
        let (dim, n) = (self.dim, self.n);
        let mut out_all = Vec::with_capacity(queries.len());
        let batch = 64usize;
        for chunk in queries.chunks(batch) {
            let b = chunk.len();
            // pre-scale queries by per-dim scale, transposed to [dim][b]
            let mut qt = vec![0f32; dim * b];
            for (qi, q) in chunk.iter().enumerate() {
                for d in 0..dim {
                    qt[d * b + qi] = q[d] * self.scale[d];
                }
            }
            let qh = self.client.create(cubecl::bytes::Bytes::from_elems(qt));
            let oh = self.client.empty(b * n * core::mem::size_of::<f32>());
            let total = (b * n) as u32;
            let threads = 256u32;
            unsafe {
                scan_sq8::launch_unchecked(
                    &self.client,
                    CubeCount::Static(total.div_ceil(threads), 1, 1),
                    CubeDim::new_1d(threads),
                    ArrayArg::from_raw_parts(qh, b * dim),
                    ArrayArg::from_raw_parts(self.corpus_w.clone(), dim * (n / 4)),
                    ArrayArg::from_raw_parts(oh.clone(), b * n),
                    n as u32,
                    b as u32,
                    dim as u32,
                );
            }
            // on-device top-k (parallel): b*T-way partial reduction over disjoint chunks, then merge.
            let tw = TOPK_WORKERS as usize;
            let ps = self.client.empty(b * tw * k * core::mem::size_of::<f32>());
            let pi = self.client.empty(b * tw * k * core::mem::size_of::<u32>());
            let os = self.client.empty(b * k * core::mem::size_of::<f32>());
            let oi = self.client.empty(b * k * core::mem::size_of::<u32>());
            let threads2 = 256u32;
            let nthreads = (b as u32) * TOPK_WORKERS;
            unsafe {
                topk_partial::launch_unchecked(
                    &self.client,
                    CubeCount::Static(nthreads.div_ceil(threads2), 1, 1),
                    CubeDim::new_1d(threads2),
                    ArrayArg::from_raw_parts(oh, b * n),
                    ArrayArg::from_raw_parts(ps.clone(), b * tw * k),
                    ArrayArg::from_raw_parts(pi.clone(), b * tw * k),
                    n as u32,
                    b as u32,
                    TOPK_WORKERS,
                    k as u32,
                );
                topk_merge::launch_unchecked(
                    &self.client,
                    CubeCount::Static((b as u32).div_ceil(64), 1, 1),
                    CubeDim::new_1d(64),
                    ArrayArg::from_raw_parts(ps, b * tw * k),
                    ArrayArg::from_raw_parts(pi, b * tw * k),
                    ArrayArg::from_raw_parts(os.clone(), b * k),
                    ArrayArg::from_raw_parts(oi.clone(), b * k),
                    b as u32,
                    TOPK_WORKERS,
                    k as u32,
                );
            }
            let sb = self.client.read_one(os).unwrap();
            let ib = self.client.read_one(oi).unwrap();
            let scores: &[f32] = bytemuck::cast_slice(&sb);
            let idxs: &[u32] = bytemuck::cast_slice(&ib);
            for qi in 0..b {
                out_all.push(self.assemble(&scores[qi * k..(qi + 1) * k], &idxs[qi * k..(qi + 1) * k]));
            }
        }
        out_all
    }

    /// Turn the GPU's unsorted top-k (scores + row indices) into sorted `SearchResult`s, dropping any
    /// padded row (index >= real count) that a `k > n` query could surface.
    fn assemble(&self, scores: &[f32], idxs: &[u32]) -> Vec<SearchResult> {
        let n_real = self.ids.len();
        let mut pairs: Vec<(f32, usize)> = scores
            .iter()
            .zip(idxs)
            .map(|(&s, &i)| (s, i as usize))
            .filter(|&(_, i)| i < n_real)
            .collect();
        pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        pairs
            .into_iter()
            .map(|(score, i)| SearchResult {
                id: self.ids[i].clone(),
                content: String::new(),
                score,
                metadata: None,
            })
            .collect()
    }

    /// Number of indexed vectors.
    pub fn len(&self) -> usize {
        self.ids.len()
    }
    /// Whether the index is empty.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    /// GPU SQ8 flat scan must recover most of the exact (f32 brute-force) top-k on real-ish data.
    /// 8-bit quantization ⇒ high-but-not-perfect recall, and a flat scan has no navigation loss.
    #[test]
    fn sq8_scan_recovers_exact_topk() {
        let (n, dim, k) = (2000usize, 256usize, 10usize);
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        // clustered data so top-k is meaningful (not a random near-tie shell)
        let centers: Vec<Vec<f32>> = (0..20)
            .map(|_| (0..dim).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect())
            .collect();
        let vecs: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                let c = &centers[i % centers.len()];
                let mut v: Vec<f32> = c.iter().map(|&x| x + (rng.random::<f32>() - 0.5) * 0.5).collect();
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.iter_mut().for_each(|x| *x /= norm + 1e-9);
                v
            })
            .collect();
        let ids: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        let index = GpuFlatIndex::build(&vecs, ids);

        let mut hits = 0usize;
        let nq = 50usize;
        for qi in 0..nq {
            let q = &vecs[qi * 7 % n];
            // exact f32 top-k (dot on unit vectors == cosine)
            let mut exact: Vec<(f32, usize)> = (0..n)
                .map(|i| (q.iter().zip(&vecs[i]).map(|(a, b)| a * b).sum::<f32>(), i))
                .collect();
            exact.sort_by(|a, b| b.0.total_cmp(&a.0));
            let truth: std::collections::HashSet<usize> =
                exact.iter().take(k).map(|&(_, i)| i).collect();
            let got: std::collections::HashSet<usize> = index
                .search(q, k)
                .into_iter()
                .map(|r| r.id.parse::<usize>().unwrap())
                .collect();
            hits += truth.intersection(&got).count();
        }
        let recall = hits as f64 / (nq * k) as f64;
        assert!(recall > 0.88, "SQ8 GPU flat recall {recall:.3} too low (kernel bug -> ~0.005)");
    }
}
