//! Warren feasibility probe — can an 8-bit code rerank a TURBORABIT-walked pool to >=0.99?
//!
//! Warren = turborabit 4-bit walk (384 B, cheapest, proven navigator) + 8-bit rerank code, no f32.
//! Phase 1 only ever measured the 8-bit as a *residual of LVQ's own 4-bit* (recon MSE 6.7e-11).
//! Warren's walk code is turborabit's, which is an unbiased ESTIMATOR, not a reconstruction — so
//! the residual cannot simply be taken against it. Two candidate rerank representations:
//!
//!   lvq8      standalone 8-bit, centroid-relative, PER-VECTOR scale (LVQ-style). 768 B.
//!   lvq4+8    LVQ 4-bit + its 8-bit residual — the known-good from Phase 1. 1152 B (packed).
//!
//! If lvq8 alone reaches the f32 ceiling, Warren is 384+768 = 1152 B/vector with a 384 B hot path.
//! If only lvq4+8 does, Warren costs 384+1152 and is much less attractive than plain lvq4x8.
//!
//! ZERO core changes: pull the pool from a turborabit index with rerank off, rerank in-harness.
//! Gates: f32 = ceiling any reranker can reach on this pool; norr = the raw turborabit ordering.
//!
//! Env: VECS_DIR (required) M=16 EFC=200 BITS=4
//! Run: VECS_DIR=<dir> cargo run -p foxstash-benches --example warren_probe --release

use foxstash_core::index::hnsw::{DistanceMetric, HNSWConfig, HNSWIndex, Storage};
use foxstash_core::vector::turborabit::TurboRabitQuantizer;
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
fn env(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.into())
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Per-vector uniform scalar quantization into `levels`, returning the reconstruction.
fn quant_recon(v: &[f32], levels: u32, out: &mut [f32]) {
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
        let c = (((x - lo) / step) + 0.5)
            .floor()
            .clamp(0.0, (levels - 1) as f32);
        *o = lo + c * step;
    }
}

fn top_k_hits(
    cand: &[usize],
    k: usize,
    truth: &HashSet<usize>,
    score: impl Fn(usize) -> f32,
) -> usize {
    let mut s: Vec<(usize, f32)> = cand.iter().map(|&i| (i, score(i))).collect();
    s.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    s.iter().take(k).filter(|(i, _)| truth.contains(i)).count()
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
    let mm: usize = env("M", "16").parse().unwrap();
    let efc: usize = env("EFC", "200").parse().unwrap();
    let bits: usize = env("BITS", "4").parse().unwrap();

    let train: Vec<Vec<f32>> = read_f32(&format!("{dir}/train.bin"))
        .chunks_exact(dim)
        .map(|r| r.to_vec())
        .collect();
    let queries: Vec<Vec<f32>> = read_f32(&format!("{dir}/test.bin"))
        .chunks_exact(dim)
        .map(|r| r.to_vec())
        .collect();
    let truth: Vec<HashSet<usize>> = read_i32(&format!("{dir}/gt.bin"))
        .chunks_exact(gtk)
        .map(|r| r.iter().take(k).map(|&i| i as usize).collect())
        .collect();

    // --- rerank codebooks: centroid, then the two candidate representations ---
    let t0 = Instant::now();
    let mut mu = vec![0f64; dim];
    for v in &train {
        for (a, &x) in mu.iter_mut().zip(v) {
            *a += x as f64;
        }
    }
    let mu: Vec<f32> = mu.iter().map(|s| (s / n as f64) as f32).collect();

    let mut lvq8 = vec![0f32; n * dim]; // standalone 8-bit
    let mut lvq48 = vec![0f32; n * dim]; // 4-bit + 8-bit residual
    let (mut r, mut r4, mut e, mut r8) = (
        vec![0f32; dim],
        vec![0f32; dim],
        vec![0f32; dim],
        vec![0f32; dim],
    );
    let (mut mse8, mut mse48) = (0f64, 0f64);
    for (i, v) in train.iter().enumerate() {
        for d in 0..dim {
            r[d] = v[d] - mu[d];
        }
        quant_recon(&r, 256, &mut r8); // standalone 8-bit of the centred vector
        quant_recon(&r, 16, &mut r4); // 4-bit primary
        for d in 0..dim {
            e[d] = r[d] - r4[d];
        }
        let mut r8b = vec![0f32; dim];
        quant_recon(&e, 256, &mut r8b); // 8-bit residual
        for d in 0..dim {
            lvq8[i * dim + d] = mu[d] + r8[d];
            lvq48[i * dim + d] = mu[d] + r4[d] + r8b[d];
            mse8 += ((v[d] - lvq8[i * dim + d]) as f64).powi(2);
            mse48 += ((v[d] - lvq48[i * dim + d]) as f64).powi(2);
        }
    }
    // Third candidate: 8-bit residual taken against TURBORABIT's own reconstruction. If this
    // works, Warren drops the redundant LVQ 4-bit -> 384 + 768 = 1152 B/vector.
    let trq = TurboRabitQuantizer::fit(&train, bits);
    let mut trres = vec![0f32; n * dim];
    let mut mse_tr = 0f64;
    let mut mse_trres = 0f64;
    {
        let (mut e2, mut r8c) = (vec![0f32; dim], vec![0f32; dim]);
        for (i, v) in train.iter().enumerate() {
            let base = trq.reconstruct(&trq.encode(v));
            for d in 0..dim {
                e2[d] = v[d] - base[d];
                mse_tr += ((v[d] - base[d]) as f64).powi(2);
            }
            quant_recon(&e2, 256, &mut r8c);
            for d in 0..dim {
                trres[i * dim + d] = base[d] + r8c[d];
                mse_trres += ((v[d] - trres[i * dim + d]) as f64).powi(2);
            }
        }
    }
    // Warren's ACTUAL rerank math: stay in rotated space so no O(dim^2) inverse rotation is
    // needed per candidate.  <q,x> = <q,c> + <R.q, r_recon + e_rot>.  The residual is quantized
    // in ROTATED space here (rotation is orthonormal so norms are preserved; it also tends to
    // gaussianise the per-dimension distribution, which suits scalar quantization).
    let rc = trq.rotate(trq.centroid());
    let mut rot_full = vec![0f32; n * dim];
    {
        let (mut e3, mut r8d) = (vec![0f32; dim], vec![0f32; dim]);
        for (i, v) in train.iter().enumerate() {
            let code = trq.encode(v);
            let r_recon = trq.reconstruct_rotated(&code);
            let centred: Vec<f32> = v.iter().zip(trq.centroid()).map(|(a, b)| a - b).collect();
            let r_true = trq.rotate(&centred);
            for d in 0..dim {
                e3[d] = r_true[d] - r_recon[d];
            }
            quant_recon(&e3, 256, &mut r8d);
            for d in 0..dim {
                rot_full[i * dim + d] = r_recon[d] + r8d[d];
            }
        }
    }
    // How many residual bits does it actually take to match f32 rerank? 8 was inherited from
    // LVQ4x8, never measured. Wider costs memory but Warren has memory to spare: at 768-d the
    // residual is `bits/8 * dim` bytes against f32's 3072.
    let widths: Vec<u32> = env("RESBITS", "8,10,12,16")
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    let mut by_width: Vec<(u32, Vec<f32>)> = Vec::new();
    for &w in &widths {
        let levels = 1u32 << w;
        let mut recon = vec![0f32; n * dim];
        let (mut e4, mut r8e) = (vec![0f32; dim], vec![0f32; dim]);
        for (i, v) in train.iter().enumerate() {
            let base = trq.reconstruct(&trq.encode(v));
            for d in 0..dim {
                e4[d] = v[d] - base[d];
            }
            quant_recon(&e4, levels, &mut r8e);
            for d in 0..dim {
                recon[i * dim + d] = base[d] + r8e[d];
            }
        }
        by_width.push((w, recon));
    }
    let cells = (n * dim) as f64;
    println!(
        "turborabit{bits} recon MSE={:.3e}  +8bit residual={:.3e}",
        mse_tr / cells,
        mse_trres / cells
    );
    println!(
        "codebooks {:.0}s | recon MSE: lvq8(768B)={:.3e}  lvq4+8(1152B)={:.3e}  ({:.0}x better)",
        t0.elapsed().as_secs_f64(),
        mse8 / cells,
        mse48 / cells,
        mse8 / mse48.max(1e-30)
    );

    // --- the walk: turborabit, rerank OFF, so search() returns its raw ordering ---
    let mut index = HNSWIndex::build_parallel(
        train.clone(),
        HNSWConfig {
            metric: DistanceMetric::Cosine,
            m: mm,
            m0: mm * 2,
            ef_construction: efc,
            storage: Storage::TurboRabit,
            rabit_bits: bits,
            rerank_candidates: 0,
            seed: Some(7),
            ..Default::default()
        },
    );
    index.set_ef_search(1000);
    println!("turborabit{bits} walk, M={mm} efc={efc}, pool from ef=1000\n");
    println!(
        "{:>6}{:>11}{:>11}{:>11}{:>11}{:>11}",
        "POOL", "f32(gate)", "norr(gate)", "lvq4+8", "tr+8bit", "tr+8 rot"
    );

    for pool in [200usize, 500, 1000] {
        let (mut hf, mut hn, mut h8, mut h48, mut htr, mut hrot) = (0usize, 0, 0, 0, 0, 0);
        let _ = &h8;
        for (q, gt) in queries.iter().zip(&truth) {
            let rq_full = trq.rotate(q);
            let qc = dot(q, trq.centroid());
            let cand: Vec<usize> = index
                .search(q, pool)
                .expect("search")
                .into_iter()
                .filter_map(|r| r.id.parse::<usize>().ok())
                .collect();
            for &i in cand.iter().take(k) {
                if gt.contains(&i) {
                    hn += 1;
                }
            }
            hf += top_k_hits(&cand, k, gt, |i| dot(q, &train[i][..]));
            h8 += top_k_hits(&cand, k, gt, |i| dot(q, &lvq8[i * dim..(i + 1) * dim]));
            h48 += top_k_hits(&cand, k, gt, |i| dot(q, &lvq48[i * dim..(i + 1) * dim]));
            htr += top_k_hits(&cand, k, gt, |i| dot(q, &trres[i * dim..(i + 1) * dim]));
            hrot += top_k_hits(&cand, k, gt, |i| {
                qc + dot(&rq_full, &rot_full[i * dim..(i + 1) * dim])
            });
        }
        let d = (nq * k) as f64;
        let mut wcols = String::new();
        for (w, recon) in &by_width {
            let mut h = 0usize;
            for (q, gt) in queries.iter().zip(&truth) {
                let cand: Vec<usize> = index
                    .search(q, pool)
                    .expect("search")
                    .into_iter()
                    .filter_map(|r| r.id.parse::<usize>().ok())
                    .collect();
                h += top_k_hits(&cand, k, gt, |i| dot(q, &recon[i * dim..(i + 1) * dim]));
            }
            wcols.push_str(&format!("  {}b={:.4}", w, h as f64 / (nq * k) as f64));
        }
        println!("{pool:>6} residual widths:{wcols}");
        println!(
            "{pool:>6}{:>11.4}{:>11.4}{:>11.4}{:>11.4}{:>11.4}",
            hf as f64 / d,
            hn as f64 / d,
            h48 as f64 / d,
            htr as f64 / d,
            hrot as f64 / d
        );
    }
    println!("\nlvq8 ~= f32  -> Warren is 384+768 = 1152 B/vec, 384 B hot path.");
    println!("only lvq4+8  -> Warren costs 384+1152, worse than plain lvq4x8. Reconsider.");
}
