//! LVQ4x8 rerank probe (experiments branch) — does an 8-bit *residual* rerank match the f32
//! rerank on a HOSTILE distribution (coco / nomic-768)? Phase 0 showed plain sq8-no-rerank caps
//! ~0.974 there and the f32 rerank buys the last ~2 pts. LVQ4x8's stage-2 is a residual code
//! (quantizes the error the 4-bit stage leaves), so it is strictly more accurate than a single
//! 8-bit reconstruction. If it clears 0.99 on coco, we can drop retained f32 everywhere.
//!
//! Design (ZERO core changes): load the sq8, rerank=0 index; for each query pull a POOL of
//! candidates in sq8 (quantized) order via search(q, POOL); rerank that SAME pool three ways —
//!   f32  : rank pool by true <q,x>         → correctness gate, must reproduce ~0.9997
//!   norr : first 100 of the sq8-ordered pool → correctness gate, must reproduce ~0.974
//!   lvq  : rank pool by <q, x_hat> where x_hat = mu + recon4 + recon8 (12 bits/dim)
//! Same pool, three rerankers → isolates reranker quality. If the two gates land on their known
//! numbers, the lvq number sitting between them is trustworthy.
//!
//! Env: VECS_DIR (required, dir with train/test/gt/meta + idx_sq8_M32_efc500_r0.snap)
//! Run: VECS_DIR=<dir> cargo run -p foxstash-benches --example lvq4x8_probe --release

use foxstash_core::index::hnsw::HNSWIndex;
use std::collections::HashSet;
use std::time::Instant;

fn read_f32(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("read {p}: {e}"))
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn read_i32(p: &str) -> Vec<i32> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("read {p}: {e}"))
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Per-vector uniform scalar quantization of `v` into `levels` bins over [min,max].
/// Returns the reconstruction. Constant vectors (max==min) reconstruct exactly to min.
fn quantize_recon(v: &[f32], levels: u32, out: &mut [f32]) {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &x in v {
        lo = lo.min(x);
        hi = hi.max(x);
    }
    let span = hi - lo;
    if span <= 0.0 {
        out.iter_mut().for_each(|o| *o = lo);
        return;
    }
    let step = span / (levels - 1) as f32;
    for (o, &x) in out.iter_mut().zip(v) {
        let code = (((x - lo) / step) + 0.5)
            .floor()
            .clamp(0.0, (levels - 1) as f32);
        *o = lo + code * step;
    }
}

fn main() {
    let dir = std::env::var("VECS_DIR").expect("set VECS_DIR");
    let meta = std::fs::read_to_string(format!("{dir}/meta.txt")).expect("meta.txt");
    let m: Vec<usize> = meta
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    let (n, dim, nq, gtk) = (m[0], m[1], m[2], m[3]);
    let k = 100usize;

    let train = read_f32(&format!("{dir}/train.bin"));
    let queries: Vec<Vec<f32>> = read_f32(&format!("{dir}/test.bin"))
        .chunks_exact(dim)
        .map(|r| r.to_vec())
        .collect();
    let gt = read_i32(&format!("{dir}/gt.bin"));
    let truth: Vec<HashSet<usize>> = gt
        .chunks_exact(gtk)
        .map(|r| r.iter().take(k).map(|&i| i as usize).collect())
        .collect();
    assert_eq!(train.len(), n * dim);
    println!(
        "{}: {n} x {dim}, {nq} q (hostile probe)",
        dir.rsplit('/').next().unwrap()
    );

    // --- LVQ4x8 codebook: global centroid, then per-vector 4-bit + 8-bit residual ---
    let t0 = Instant::now();
    let mut mu = vec![0f64; dim];
    for row in train.chunks_exact(dim) {
        for (a, &x) in mu.iter_mut().zip(row) {
            *a += x as f64;
        }
    }
    let mu: Vec<f32> = mu.iter().map(|s| (s / n as f64) as f32).collect();

    let mut xhat = vec![0f32; n * dim]; // full LVQ4x8 reconstruction, mu + recon4 + recon8
    let (mut r, mut recon4, mut e, mut recon8) = (
        vec![0f32; dim],
        vec![0f32; dim],
        vec![0f32; dim],
        vec![0f32; dim],
    );
    let (mut mse4, mut mse8) = (0f64, 0f64); // reconstruction sanity: residual must shrink error
    for (i, row) in train.chunks_exact(dim).enumerate() {
        for d in 0..dim {
            r[d] = row[d] - mu[d];
        }
        quantize_recon(&r, 16, &mut recon4); // 4-bit primary
        for d in 0..dim {
            e[d] = r[d] - recon4[d];
        }
        quantize_recon(&e, 256, &mut recon8); // 8-bit residual
        let xh = &mut xhat[i * dim..(i + 1) * dim];
        for d in 0..dim {
            xh[d] = mu[d] + recon4[d] + recon8[d];
            let e4 = row[d] - (mu[d] + recon4[d]);
            let e48 = row[d] - xh[d];
            mse4 += (e4 * e4) as f64;
            mse48_acc(&mut mse8, e48);
        }
    }
    let cells = (n * dim) as f64;
    println!(
        "codebook {:.1}s | recon MSE: 4-bit={:.3e}  4+8-bit={:.3e}  (residual cuts error {:.1}x)",
        t0.elapsed().as_secs_f64(),
        mse4 / cells,
        mse8 / cells,
        mse4 / mse8.max(1e-30)
    );

    // --- load the sq8, rerank=0 index (candidate source in quantized order) ---
    let snap = format!("{dir}/idx_sq8_M32_efc500_r0.snap");
    let t0 = Instant::now();
    let mut index =
        HNSWIndex::snapshot_from_file(std::path::Path::new(&snap)).expect("load sq8 snap");
    println!("loaded sq8 snapshot {:.1}s", t0.elapsed().as_secs_f64());
    index.set_ef_search(1000); // >= max POOL, so search() returns the true top-POOL of the beam

    println!(
        "\n{:>5} {:>10} {:>10} {:>10}",
        "POOL", "f32(gate)", "norr(gate)", "LVQ4x8"
    );
    for pool in [200usize, 400, 800] {
        let (mut h_f32, mut h_norr, mut h_lvq) = (0usize, 0usize, 0usize);
        for (q, gtset) in queries.iter().zip(&truth) {
            let cand: Vec<usize> = index
                .search(q, pool)
                .expect("search")
                .into_iter()
                .filter_map(|r| r.id.parse::<usize>().ok())
                .collect();

            // gate: no-rerank = first 100 in sq8 order
            for &id in cand.iter().take(k) {
                if gtset.contains(&id) {
                    h_norr += 1;
                }
            }
            // gate: f32 rerank
            h_f32 += top_k_hits(&cand, k, gtset, |id| {
                dot(q, &train[id * dim..(id + 1) * dim])
            });
            // the answer: LVQ4x8 reconstruction rerank
            h_lvq += top_k_hits(&cand, k, gtset, |id| {
                dot(q, &xhat[id * dim..(id + 1) * dim])
            });
        }
        let denom = (nq * k) as f64;
        println!(
            "{pool:>5} {:>10.4} {:>10.4} {:>10.4}",
            h_f32 as f64 / denom,
            h_norr as f64 / denom,
            h_lvq as f64 / denom
        );
    }
}

fn mse48_acc(acc: &mut f64, e: f32) {
    *acc += (e * e) as f64;
}

/// Rank candidate ids by `score` (desc = nearest for normalized dot), count how many of the
/// top-k are in the ground-truth set.
fn top_k_hits(
    cand: &[usize],
    k: usize,
    truth: &HashSet<usize>,
    score: impl Fn(usize) -> f32,
) -> usize {
    let mut scored: Vec<(usize, f32)> = cand.iter().map(|&id| (id, score(id))).collect();
    scored.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    scored
        .iter()
        .take(k)
        .filter(|(id, _)| truth.contains(id))
        .count()
}
