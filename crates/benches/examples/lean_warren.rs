//! lean-warren: does a graph built on FULL distances navigate well when WALKED with projected
//! distances? The clean isolation of the hypothesis the `projection_graph` gate couldn't test.
//!
//! That gate built the graph IN projected space — bad edges AND a fuzzy walk, double damage, and it
//! lost. But edges and walk are separable. Here there is ONE full-768 graph, and one hand-written
//! layer-0 beam search parameterised by the distance function. Running it with FULL distances vs
//! PROJECTED distances, over the identical graph and identical walk code, isolates exactly one
//! variable: the representation the walk navigates by.
//!
//! The decider is **dist/query at matched recall**. If the projected walk needs ~the same number of
//! distances as the full walk, navigation survived (good edges carry it), and since projected
//! distances are ~34% cheaper (bandwidth), QPS wins — lean-warren is real. If it needs far more,
//! the projection damages navigation even on good edges, and the idea is dead.
//!
//! Env: VECS_DIR (required) DPROJ=384 M=32 EFC=500 POOL=500
//! Run: VECS_DIR=<dir> cargo run -p foxstash-benches --example lean_warren --release

use foxstash_core::index::hnsw::{DistanceMetric, HNSWConfig, HNSWIndex, Storage};
use foxstash_core::vector::projection::PcaProjection;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};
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

/// f32 wrapped for heap ordering.
#[derive(Clone, Copy, PartialEq)]
struct Sf(f32);
impl Eq for Sf {}
impl PartialOrd for Sf {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Sf {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0)
    }
}

/// Greedy layer-0 beam search over `index`, ranking nodes by `score` (higher = closer). Returns the
/// top-`pool` node ids and the number of `score` calls made (= dist/query). Identical to HNSW's
/// `search_layer`; the only thing the caller varies is what `score` computes distance in.
fn walk(
    index: &HNSWIndex,
    start: usize,
    ef: usize,
    pool: usize,
    n: usize,
    score: impl Fn(usize) -> f32,
) -> (Vec<usize>, u64) {
    let mut visited = vec![false; n];
    let mut count = 0u64;
    let s0 = score(start);
    count += 1;
    visited[start] = true;
    // candidates: max-heap by score (explore best first)
    let mut cand: BinaryHeap<(Sf, u32)> = BinaryHeap::new();
    cand.push((Sf(s0), start as u32));
    // results: min-heap (Reverse) capped at `ef`, so the root is the WORST kept
    let mut res: BinaryHeap<Reverse<(Sf, u32)>> = BinaryHeap::new();
    res.push(Reverse((Sf(s0), start as u32)));

    while let Some((Sf(cs), c)) = cand.pop() {
        let worst = res
            .peek()
            .map(|Reverse((Sf(s), _))| *s)
            .unwrap_or(f32::NEG_INFINITY);
        if res.len() >= ef && cs < worst {
            break;
        }
        for &nb in index.neighbors_l0(c as usize) {
            if !visited[nb as usize] {
                visited[nb as usize] = true;
                let s = score(nb as usize);
                count += 1;
                let worst = res
                    .peek()
                    .map(|Reverse((Sf(s), _))| *s)
                    .unwrap_or(f32::NEG_INFINITY);
                if res.len() < ef || s > worst {
                    cand.push((Sf(s), nb));
                    res.push(Reverse((Sf(s), nb)));
                    if res.len() > ef {
                        res.pop();
                    }
                }
            }
        }
    }
    let mut out: Vec<(f32, usize)> = res
        .into_iter()
        .map(|Reverse((Sf(s), i))| (s, i as usize))
        .collect();
    out.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    out.truncate(pool);
    (out.into_iter().map(|(_, i)| i).collect(), count)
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

    // ONE graph, built on full 768-d exact distances.
    let t = Instant::now();
    let index = HNSWIndex::build_parallel(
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
    println!("full 768-d graph build {:.0}s", t.elapsed().as_secs_f64());

    // Per-node arrays, indexed by internal node id: the node's own full vector and its projection.
    let pca = PcaProjection::fit(
        &train
            .iter()
            .step_by((n / 60000).max(1))
            .cloned()
            .collect::<Vec<_>>(),
        dp,
        7,
    );
    let full_by_node: Vec<Vec<f32>> = (0..n).map(|nid| index.embedding_of(nid).to_vec()).collect();
    let proj_by_node: Vec<Vec<f32>> = full_by_node.iter().map(|v| pca.project_base(v)).collect();
    let row_of: Vec<usize> = (0..n).map(|nid| index.original_row(nid)).collect();
    let queries_p: Vec<Vec<f32>> = queries.iter().map(|q| pca.project_query(q)).collect();
    let start = index.entry_point().unwrap();
    println!("projected {dp}-d node arrays ready\n");

    println!("coco {n}x{dim}, k={k} | M={mm} efc={efc} pool={pool}  (same graph, walk differs)\n");
    println!(
        "{:>6}   {:>9}{:>9}{:>7}   {:>9}{:>9}{:>7}",
        "ef", "full:rec", "dist/q", "QPS", "lean:rec", "dist/q", "QPS"
    );

    for ef in [100usize, 200, 500, 800, 1200] {
        // FULL walk: score by true cosine; top-k directly (no rerank). Same walk code as lean, so
        // the wall-clock RATIO is fair — only the scored dimension (768 vs 384) + rerank differ.
        let (mut hf, mut cf) = (0usize, 0u64);
        let t = Instant::now();
        for (i, q) in queries.iter().enumerate() {
            let (res, c) = walk(&index, start, ef, k, n, |nid| dot(q, &full_by_node[nid]));
            cf += c;
            let got: HashSet<usize> = res.iter().map(|&nid| row_of[nid]).collect();
            hf += truth[i].intersection(&got).count();
        }
        let qf = nq as f64 / t.elapsed().as_secs_f64();
        // LEAN walk: score by projected IP; pool → rerank by full cosine → top-k. Includes the
        // query projection + the full-dim rerank — the whole lean-warren query cost.
        let (mut hl, mut cl) = (0usize, 0u64);
        let t = Instant::now();
        for i in 0..nq {
            let qp = &queries_p[i];
            let (res, c) = walk(&index, start, ef.max(pool), pool, n, |nid| {
                dot(qp, &proj_by_node[nid])
            });
            cl += c;
            let mut rr: Vec<(f32, usize)> = res
                .iter()
                .map(|&nid| (dot(&queries[i], &full_by_node[nid]), nid))
                .collect();
            let kk = k.min(rr.len());
            rr.select_nth_unstable_by(kk.saturating_sub(1), |a, b| b.0.total_cmp(&a.0));
            let got: HashSet<usize> = rr[..kk].iter().map(|&(_, nid)| row_of[nid]).collect();
            hl += truth[i].intersection(&got).count();
        }
        let ql = nq as f64 / t.elapsed().as_secs_f64();
        println!(
            "{ef:>6}   {:>9.4}{:>9.0}{qf:>7.0}   {:>9.4}{:>9.0}{ql:>7.0}",
            hf as f64 / (nq * k) as f64,
            cf as f64 / nq as f64,
            hl as f64 / (nq * k) as f64,
            cl as f64 / nq as f64
        );
    }
    println!(
        "\nDECIDER: at matched recall, is lean's dist/q ~= full's? If yes, good edges carry the"
    );
    println!(
        "projected walk → lean-warren is real (cheaper distances, same count). If lean needs far"
    );
    println!("more distances, projection damages navigation even on good edges → dead.");
}
