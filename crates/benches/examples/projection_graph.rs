//! The Phase-1 GATE: does a 384-d projected WALK through a real graph turn ns/dist savings into
//! real QPS at matched recall? The earlier probe reranked a BRUTE-FORCE pool; a graph walk in
//! projected space navigates differently, so this is the number that decides whether the wrapper
//! is worth building.
//!
//! Builds two real indices on coco/nomic: full 768-d f32 (baseline) and PCA-projected d'-d f32.
//! The projected path is the wrapper's exact query flow: project the query, walk in d', rerank the
//! pool against the retained full 768-d. Reports both recall/QPS curves so they compare directly.
//!
//! Env: VECS_DIR (required)  DPROJ=384  M=32 EFC=500  POOL=500
//! Run: VECS_DIR=<dir> cargo run -p foxstash-benches --example projection_graph --release

use foxstash_core::index::hnsw::{DistanceMetric, HNSWConfig, HNSWIndex, Storage};
use foxstash_core::vector::projection::PcaProjection;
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

fn main() {
    let dir = std::env::var("VECS_DIR").expect("set VECS_DIR");
    let meta = std::fs::read_to_string(format!("{dir}/meta.txt")).expect("meta.txt");
    let m: Vec<usize> = meta
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    let (n, dim, nq, gtk) = (m[0], m[1], m[2], m[3]);
    let k = 100usize;
    let dp: usize = env("DPROJ", "384").parse().unwrap();
    let mm: usize = env("M", "32").parse().unwrap();
    let efc: usize = env("EFC", "500").parse().unwrap();
    let pool: usize = env("POOL", "500").parse().unwrap();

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

    // ── baseline: full 768-d f32 ──
    let t = Instant::now();
    let mut full = HNSWIndex::build_parallel(
        train.clone(),
        HNSWConfig {
            metric: DistanceMetric::Cosine,
            m: mm,
            m0: mm * 2,
            ef_construction: efc,
            storage: Storage::F32,
            rerank_candidates: 0,
            seed: Some(7),
            ..Default::default()
        },
    );
    println!("full 768-d build {:.0}s", t.elapsed().as_secs_f64());

    // ── projected: fit PCA, project, build a normal d'-d index ──
    //
    // The projected space is NOT a unit-cosine space — project_base returns Pᵀ(x−μ) with varying
    // norms, and the ranking that approximates true cosine is raw INNER PRODUCT ⟨proj_q, proj_x⟩,
    // not cosine-of-projected. A metric-space graph does L2/cosine, not MIPS. So reduce MIPS→L2
    // (Neyshabur–Srebro): augment every base vector with one coord φ = sqrt(M² − ‖p‖²), M = max
    // norm, making all base norms exactly M; augment the query with 0. Then
    //   L2²(aug_q, aug_x) = ‖proj_q‖² + M² − 2⟨proj_q, proj_x⟩
    // and for a fixed query, L2-nearest ⟺ max-inner-product. One extra dimension buys correctness.
    let t = Instant::now();
    let sample: Vec<Vec<f32>> = train.iter().step_by((n / 60000).max(1)).cloned().collect();
    let pca = PcaProjection::fit(&sample, dp, 7);
    let train_p: Vec<Vec<f32>> = train.iter().map(|x| pca.project_base(x)).collect();
    let m2_max = train_p.iter().map(|p| dot(p, p)).fold(0f32, f32::max);
    let aug_base: Vec<Vec<f32>> = train_p
        .iter()
        .map(|p| {
            let mut v = p.clone();
            v.push((m2_max - dot(p, p)).max(0.0).sqrt());
            v
        })
        .collect();
    let queries_p: Vec<Vec<f32>> = queries
        .iter()
        .map(|q| {
            let mut v = pca.project_query(q);
            v.push(0.0); // query augmented with 0
            v
        })
        .collect();
    let mut inner = HNSWIndex::build_parallel(
        aug_base,
        HNSWConfig {
            metric: DistanceMetric::L2, // L2 on the augmented vectors == MIPS on the projected
            m: mm,
            m0: mm * 2,
            ef_construction: efc,
            storage: Storage::F32,
            rerank_candidates: 0,
            seed: Some(7),
            ..Default::default()
        },
    );
    println!(
        "projected {dp}-d (+1 MIPS aug) fit+build {:.0}s\n",
        t.elapsed().as_secs_f64()
    );

    println!("coco {n}x{dim}, k={k} | M={mm} efc={efc} pool={pool}");
    println!("(projected path = project query + walk in {dp}-d + rerank pool vs full 768-d)\n");
    println!(
        "{:>6}{:>13}{:>9}   {:>13}{:>9}",
        "ef", "recall(768)", "QPS", "recall(proj)", "QPS"
    );

    for ef in [100usize, 200, 500, 800, 1200] {
        // baseline full
        full.set_ef_search(ef);
        let t = Instant::now();
        let mut hb = 0usize;
        for (q, gt) in queries.iter().zip(&truth) {
            let got: HashSet<usize> = full
                .search(q, k)
                .expect("s")
                .into_iter()
                .filter_map(|r| r.id.parse::<usize>().ok())
                .collect();
            hb += gt.intersection(&got).count();
        }
        let qb = nq as f64 / t.elapsed().as_secs_f64();

        // projected: walk in d' for `pool`, rerank vs full 768-d
        inner.set_ef_search(ef.max(pool));
        let t = Instant::now();
        let mut hp = 0usize;
        for i in 0..nq {
            let cand: Vec<usize> = inner
                .search(&queries_p[i], pool)
                .expect("s")
                .into_iter()
                .filter_map(|r| r.id.parse::<usize>().ok())
                .collect();
            let mut rr: Vec<(f32, usize)> = cand
                .iter()
                .map(|&c| (dot(&queries[i], &train[c]), c))
                .collect();
            let kk = k.min(rr.len());
            rr.select_nth_unstable_by(kk.saturating_sub(1), |a, b| b.0.total_cmp(&a.0));
            let got: HashSet<usize> = rr[..kk].iter().map(|&(_, c)| c).collect();
            hp += truth[i].intersection(&got).count();
        }
        let qp = nq as f64 / t.elapsed().as_secs_f64();

        println!(
            "{ef:>6}{:>13.4}{qb:>9.0}   {:>13.4}{qp:>9.0}",
            hb as f64 / (nq * k) as f64,
            hp as f64 / (nq * k) as f64
        );
    }
    println!("\nGATE: at matched recall >=0.99, does projected QPS beat full 768-d? If yes, the");
    println!("34% ns/dist saving survives the real graph and the wrapper is worth building.");
}
