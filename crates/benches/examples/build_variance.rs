//! How much does the PARALLEL BUILDER's non-determinism move recall and QPS?
//!
//! Two builds of an identical config ranked `SQ8` and `TurboRabit` in opposite orders
//! (2026-07-18: 2,284 vs 1,418 — SQ8 wins; 2026-07-19: 2,331 vs 2,411 — TurboRabit wins), and
//! `F32`'s recall ceiling moved 0.9988 → 0.9999 with nothing on its path changed. The parallel
//! builder is not reproducible even at a fixed seed, so **the graph-to-graph spread can exceed the
//! difference between the things you are trying to compare.**
//!
//! This harness measures that spread directly: build the SAME config K times and report
//! min/median/max of recall and QPS per storage. Use it as the gate before any claim of the form
//! "storage A beats storage B" — if the modes' intervals overlap, a single build is not evidence.
//!
//! Note this repeats BUILDS, not seeds. Varying the seed would understate the problem: the
//! non-determinism comes from the parallel insert schedule, not the RNG.
//!
//! Env:  VECS_DIR (required), STORAGES=sq8,turborabit4,lvq4x8  REPEATS=3  N=100000 (0 = all)
//!       M=16 EFC=200 RERANK=200 EF=200
//! Run:  VECS_DIR=<dir> REPEATS=3 cargo run -p foxstash-benches --example build_variance --release

use foxstash_core::index::hnsw::{DistanceMetric, HNSWConfig, HNSWIndex, Storage};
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

fn parse_storage(s: &str) -> (Storage, usize) {
    match s {
        "f32" => (Storage::F32, 0),
        "sq8" => (Storage::SQ8, 0),
        "lvq4x8" => (Storage::Lvq4x8, 0),
        o if o.starts_with("turborabit") => (
            Storage::TurboRabit,
            o["turborabit".len()..].parse().unwrap_or(4),
        ),
        o => panic!("unsupported storage {o}"),
    }
}

/// min / median / max, and the spread as a percentage of the median — the number that decides
/// whether a single build could have told you anything.
fn spread(mut v: Vec<f64>) -> (f64, f64, f64, f64) {
    v.sort_by(f64::total_cmp);
    let (lo, hi, med) = (v[0], v[v.len() - 1], v[v.len() / 2]);
    (
        lo,
        med,
        hi,
        if med != 0.0 {
            (hi - lo) / med * 100.0
        } else {
            0.0
        },
    )
}

fn main() {
    let dir = std::env::var("VECS_DIR").expect("set VECS_DIR");
    let meta = std::fs::read_to_string(format!("{dir}/meta.txt")).expect("meta.txt");
    let m: Vec<usize> = meta
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    let (n_all, dim, nq, gtk) = (m[0], m[1], m[2], m[3]);
    let k = 100usize;

    let repeats: usize = env("REPEATS", "3").parse().unwrap();
    let n_req: usize = env("N", "100000").parse().unwrap();
    let n = if n_req == 0 { n_all } else { n_req.min(n_all) };
    let (mm, efc): (usize, usize) = (
        env("M", "16").parse().unwrap(),
        env("EFC", "200").parse().unwrap(),
    );
    let rerank: usize = env("RERANK", "200").parse().unwrap();
    let ef: usize = env("EF", "200").parse().unwrap();
    let storages = env("STORAGES", "sq8,turborabit4,lvq4x8");

    let train: Vec<Vec<f32>> = read_f32(&format!("{dir}/train.bin"))
        .chunks_exact(dim)
        .take(n)
        .map(|r| r.to_vec())
        .collect();
    let queries: Vec<Vec<f32>> = read_f32(&format!("{dir}/test.bin"))
        .chunks_exact(dim)
        .map(|r| r.to_vec())
        .collect();

    // Ground truth: the shipped gt is for the FULL corpus, so on a subset it is wrong. Recompute
    // by brute force when subsetting — a truncated-corpus recall scored against full-corpus truth
    // would be silently deflated, which is exactly the kind of proxy this harness exists to avoid.
    let truth: Vec<HashSet<usize>> = if n == n_all {
        read_i32(&format!("{dir}/gt.bin"))
            .chunks_exact(gtk)
            .map(|r| r.iter().take(k).map(|&i| i as usize).collect())
            .collect()
    } else {
        eprintln!("subset n={n}: recomputing brute-force ground truth for {nq} queries...");
        queries
            .iter()
            .map(|q| {
                let mut d: Vec<(f32, usize)> = train
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let dot: f32 = q.iter().zip(v).map(|(a, b)| a * b).sum();
                        let nv: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                        (-dot / nv.max(1e-12), i)
                    })
                    .collect();
                d.sort_by(|a, b| a.0.total_cmp(&b.0));
                d.iter().take(k).map(|(_, i)| *i).collect()
            })
            .collect()
    };

    println!(
        "{n} x {dim}, {nq} q | M={mm} efc={efc} ef={ef} rerank={rerank} | {repeats} builds each\n"
    );
    println!(
        "{:<13}{:>10}{:>10}{:>10}{:>9}   {:>8}{:>8}{:>8}{:>9}",
        "storage",
        "rec.min",
        "rec.med",
        "rec.max",
        "spread%",
        "qps.min",
        "qps.med",
        "qps.max",
        "spread%"
    );

    for s in storages.split(',') {
        let (storage, bits) = parse_storage(s);
        let (mut recs, mut qpss) = (Vec::new(), Vec::new());
        for _ in 0..repeats {
            let config = HNSWConfig {
                metric: DistanceMetric::Cosine,
                m: mm,
                m0: mm * 2,
                ef_construction: efc,
                storage,
                rabit_bits: bits,
                rerank_candidates: if storage == Storage::F32 { 0 } else { rerank },
                // Deliberately the SAME seed every repeat: the point is that this does not make
                // the build reproducible.
                seed: Some(7),
                ..Default::default()
            };
            let mut index = HNSWIndex::build_parallel(train.clone(), config);
            index.set_ef_search(ef);
            let t0 = Instant::now();
            let mut hits = 0usize;
            for (q, gt) in queries.iter().zip(&truth) {
                let got: HashSet<usize> = index
                    .search(q, k)
                    .expect("search")
                    .into_iter()
                    .filter_map(|r| r.id.parse::<usize>().ok())
                    .collect();
                hits += gt.intersection(&got).count();
            }
            qpss.push(nq as f64 / t0.elapsed().as_secs_f64());
            recs.push(hits as f64 / (nq * k) as f64);
        }
        let (rl, rm, rh, rs) = spread(recs);
        let (ql, qm, qh, qs) = spread(qpss);
        println!(
            "{s:<13}{rl:>10.4}{rm:>10.4}{rh:>10.4}{rs:>8.2}%   {ql:>8.0}{qm:>8.0}{qh:>8.0}{qs:>8.1}%"
        );
    }
    println!(
        "\nIf two storages' [min,max] intervals overlap, a single build cannot rank them.\n\
         This repeats BUILDS at a FIXED seed — the spread below is pure builder non-determinism."
    );
}
