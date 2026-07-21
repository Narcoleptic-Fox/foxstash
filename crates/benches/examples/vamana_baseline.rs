//! Step 0 for the Vamana work: **distance calls at matched recall**, on the real target data.
//!
//! Vamana's entire claim is "α-RNG pruning reaches the same recall in fewer distance calls".
//! Codex's own warning is that α can cut calls while forcing enough extra `ef` to erase the gain.
//! Neither can be judged without today's number, and `work_per_query.rs` cannot produce it — it is
//! SIFT-format, L2, k=10, while the question lives on coco/nomic-768, cosine, k=100.
//!
//! Prints the **whole curve**, not a scalar. `QPS@≥0.99`-style summaries are a max over a
//! threshold-filtered set, so they turn a sub-1% recall wobble into a 1.7× reported swing when an
//! operating point crosses the line (see `docs/lessons/threshold-cliff` in the KB). To compare
//! Vamana against this you want, at matched recall: **dist/query** (is the graph better?) and
//! **ns/dist** (is the inner loop better?). Those have different fixes; QPS conflates them.
//!
//! Env:  VECS_DIR (required)  N=0 (0 = all)  M=16 EFC=200 STORAGE=f32|sq8|turborabit4|lvq4x8
//!       RERANK=200
//! Run:  VECS_DIR=<dir> cargo run -p foxstash-benches --example vamana_baseline --release

use foxstash_core::index::hnsw::{BuildStrategy, DistanceMetric, HNSWConfig, HNSWIndex, Storage};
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

fn main() {
    let dir = std::env::var("VECS_DIR").expect("set VECS_DIR");
    let meta = std::fs::read_to_string(format!("{dir}/meta.txt")).expect("meta.txt");
    let m: Vec<usize> = meta
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    let (n_all, dim_full, nq, gtk) = (m[0], m[1], m[2], m[3]);
    let k = 100usize;

    // DIM prefix-truncation, to answer bandwidth-bound vs latency-bound. A nomic-768 PREFIX is not
    // a valid embedding — recall becomes meaningless — but ns/dist is a pure per-distance TIMING,
    // valid regardless of what the vectors mean. If ns/dist scales with DIM we are bandwidth-bound
    // (→ LeanVec: fewer dims); if it stays flat we are fetch-latency-bound (→ FastScan: batch the
    // random reads). Renormalise the prefix so cosine still has unit vectors to walk on.
    let dim: usize = env("DIM", &dim_full.to_string()).parse().unwrap();
    assert!(dim <= dim_full);

    let (mm, efc): (usize, usize) = (
        env("M", "16").parse().unwrap(),
        env("EFC", "200").parse().unwrap(),
    );
    let storage_s = env("STORAGE", "f32");
    let (storage, bits) = match storage_s.as_str() {
        "f32" => (Storage::F32, 0),
        "sq8" => (Storage::SQ8, 0),
        "lvq4x8" => (Storage::Lvq4x8, 0),
        "warren" => (Storage::Warren, 4),
        s if s.starts_with("turborabit") => (
            Storage::TurboRabit,
            s["turborabit".len()..].parse().unwrap_or(4),
        ),
        s => panic!("unsupported storage {s}"),
    };
    let rerank: usize = if storage == Storage::F32 {
        0
    } else {
        env("RERANK", "200").parse().unwrap()
    };

    let prefix = |r: &[f32]| {
        let mut v = r[..dim].to_vec();
        let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if n > 0.0 {
            for x in &mut v {
                *x /= n;
            }
        }
        v
    };
    let train: Vec<Vec<f32>> = read_f32(&format!("{dir}/train.bin"))
        .chunks_exact(dim_full)
        .map(|r| prefix(r))
        .collect();
    let queries: Vec<Vec<f32>> = read_f32(&format!("{dir}/test.bin"))
        .chunks_exact(dim_full)
        .map(|r| prefix(r))
        .collect();
    let truth: Vec<HashSet<usize>> = read_i32(&format!("{dir}/gt.bin"))
        .chunks_exact(gtk)
        .map(|r| r.iter().take(k).map(|&i| i as usize).collect())
        .collect();
    assert_eq!(train.len(), n_all);

    let builder = env("BUILDER", "hnsw");
    let alpha: f32 = env("ALPHA", "1.2").parse().unwrap();
    // ML=0 collapses HNSW to a SINGLE layer (random_level -> 0 for every node, and
    // build_parallel's layer sizing folds to one batch). That is the control that separates
    // "Vamana's pruning is better" from "having no upper-layer `connections` to pointer-chase
    // is better" — the two explanations for the ns/dist improvement.
    let ml: f32 = env("ML", "0")
        .parse()
        .map(|v: f32| if v > 0.0 { v } else { 1.0 / (mm as f32).ln() })
        .unwrap();
    let ml: f32 = if std::env::var("ML").as_deref() == Ok("0") {
        0.0
    } else {
        ml
    };
    let t0 = Instant::now();
    let cfg = HNSWConfig {
        metric: DistanceMetric::Cosine,
        m: mm,
        m0: mm * 2,
        ef_construction: efc,
        storage,
        rabit_bits: bits,
        rerank_candidates: rerank,
        vamana_alpha: alpha,
        ml,
        // The parallel builder's ZeroNode is a fixed [PointId; M0_MAX=64] array, so it caps at
        // m0<=64 (i.e. M<=32). hnswlib's best coco arm is M=48. Sequential has no such cap — ~5x
        // slower, but it answers whether the cap costs us anything before we touch the constant.
        build_strategy: if env("SEQ", "0") == "1" {
            BuildStrategy::Sequential
        } else {
            BuildStrategy::Parallel
        },
        seed: Some(7),
        ..Default::default()
    };
    // Same data, same metric, same storage, same degree budget — only the GRAPH differs.
    let mut index = match builder.as_str() {
        "vamana" => HNSWIndex::build_vamana(train, cfg),
        _ if env("SEQ", "0") == "1" => HNSWIndex::build(train, cfg),
        _ => HNSWIndex::build_parallel(train, cfg),
    };
    println!(
        "{n_all} x {dim}, {nq} q, k={k} | builder={builder} alpha={alpha} ml={ml:.3} {storage_s} M={mm} m0={} efc={efc} rerank={rerank} | build {:.0}s",
        mm * 2,
        t0.elapsed().as_secs_f64()
    );
    // Degree utilisation: the arena block reserves m0 slots regardless, so a FULLER adjacency
    // means more distance computations amortised over the same node-block fetch. That is a
    // candidate explanation for an ns/dist difference that graph topology alone would not give.
    {
        let degs: Vec<usize> = (0..index.len()).map(|i| index.degree_l0(i)).collect();
        let sum: usize = degs.iter().sum();
        let full = degs.iter().filter(|&&d| d >= mm * 2).count();
        println!(
            "degree_l0: mean {:.1} / m0={}  ({:.0}% saturated, min {}, max {})",
            sum as f64 / degs.len() as f64,
            mm * 2,
            100.0 * full as f64 / degs.len() as f64,
            degs.iter().min().unwrap(),
            degs.iter().max().unwrap()
        );
    }
    println!("\nAt MATCHED RECALL, compare dist/query (graph) and ns/dist (inner loop).\n");
    println!(
        "{:>12}{:>11}{:>13}{:>11}{:>10}",
        "ef/rerank", "recall@100", "dist/query", "ns/dist", "QPS"
    );

    let reranks: Vec<usize> = env("RERANKS", "200")
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    for ef in [200usize, 500, 800, 1200] {
        for &rr in &reranks {
            if rerank > 0 {
                index.set_rerank_candidates(rr).expect("set rerank");
            }
            index.set_ef_search(ef);
            let mut searcher = index.searcher();
            searcher.reset_stats();
            let t = Instant::now();
            let mut hits = 0usize;
            for (q, gt) in queries.iter().zip(&truth) {
                let got: HashSet<usize> = searcher
                    .search(q, k)
                    .expect("search")
                    .into_iter()
                    .filter_map(|r| r.id.parse::<usize>().ok())
                    .collect();
                hits += gt.intersection(&got).count();
            }
            let secs = t.elapsed().as_secs_f64();
            let calls = searcher.distance_calls();
            println!(
                "{ef:>6}/{rr:<5}{:>11.4}{:>13.0}{:>11.1}{:>10.0}",
                hits as f64 / (nq * k) as f64,
                calls as f64 / nq as f64,
                secs * 1e9 / calls as f64,
                nq as f64 / secs
            );
        }
    }
    println!(
        "\ndist/query = is the GRAPH better.  ns/dist = is the INNER LOOP better.\n\
         QPS conflates them, and at a recall threshold it is a step function — compare the curve."
    );
}
