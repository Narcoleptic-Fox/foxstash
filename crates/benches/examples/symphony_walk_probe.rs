//! Phase 0.5 for SymphonyQG: does the 2× *distance-step* win from Phase 0 survive as **end-to-end
//! QPS** in a real beam walk (which also pays heap + navigation overhead)?
//!
//! One real layer-0 beam search, run two ways over the SAME graph and the SAME SQ8 codes:
//!   SCATTER : each neighbour's code read from `codes[nb]`            — what foxstash does today
//!   CONTIG  : each neighbour's code read from a per-node contiguous run — the SymphonyQG layout
//! The codes are byte-identical between the two, so the scoring, the navigation, and the node set
//! visited are identical — recall matches by construction and the walks return the SAME results
//! (asserted). The ONLY difference is where the neighbour code is fetched from, so the QPS ratio is
//! the *net* end-to-end effect of co-located codes, heap/nav overhead included.
//!
//! This is the number Phase 0 could not give: Phase 0 timed the distance step in isolation (2.1–2.5×);
//! here that step is diluted by everything else a query does. Expect less than 2×.
//!
//! Env: VECS_DIR (required)  N=150000  M=16  EFC=200  EF=200  K=10
//! Run: VECS_DIR=<dir> cargo run -p foxstash-benches --example symphony_walk_probe --release

use foxstash_core::index::hnsw::{DistanceMetric, HNSWConfig, HNSWIndex, Storage};
use foxstash_core::vector::simd::sq8_asymmetric_dot_simd;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::hint::black_box;
use std::time::Instant;

fn read_f32(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("read {p}: {e}"))
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn env(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.into())
}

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

/// Layer-0 beam search, ranking by `score(current, i, neighbour)` (higher = closer). Identical to
/// HNSW's `search_layer`; the caller varies only where `score` reads the neighbour's code from.
fn walk(
    index: &HNSWIndex,
    start: usize,
    ef: usize,
    k: usize,
    n: usize,
    score: impl Fn(usize, usize, usize) -> f32,
) -> Vec<usize> {
    let mut visited = vec![false; n];
    let s0 = score(start, 0, start);
    visited[start] = true;
    let mut cand: BinaryHeap<(Sf, u32)> = BinaryHeap::new();
    cand.push((Sf(s0), start as u32));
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
        for (i, &nb) in index.neighbors_l0(c as usize).iter().enumerate() {
            let nb = nb as usize;
            if !visited[nb] {
                visited[nb] = true;
                let s = score(c as usize, i, nb);
                let worst = res
                    .peek()
                    .map(|Reverse((Sf(s), _))| *s)
                    .unwrap_or(f32::NEG_INFINITY);
                if res.len() < ef || s > worst {
                    cand.push((Sf(s), nb as u32));
                    res.push(Reverse((Sf(s), nb as u32)));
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
    out.truncate(k);
    out.into_iter().map(|(_, i)| i).collect()
}

fn main() {
    let dir = std::env::var("VECS_DIR").expect("set VECS_DIR");
    let meta = std::fs::read_to_string(format!("{dir}/meta.txt")).expect("meta.txt");
    let m: Vec<usize> = meta.split_whitespace().map(|x| x.parse().unwrap()).collect();
    let (n_total, full_dim, nq_total) = (m[0], m[1], m[2]);
    // CODE_DIM sweeps the code SIZE self-consistently: graph, codes, and walk all use the first
    // `dim` dims, so navigation stays realistic at each size. A `dim`-byte SQ8 code has the same
    // per-distance COST as a `dim`-bit (=dim/8-byte)... no — as a same-byte-count code of any kind,
    // and the overhead ceiling depends on that cost vs the fixed heap/nav. So CODE_DIM=96 measures
    // the ceiling for a ~96-byte-code walk ≈ the 1-bit/768-d compact operating point.
    let dim: usize = env("CODE_DIM", &full_dim.to_string()).parse().unwrap();
    assert!(dim <= full_dim);
    let n = env("N", "150000").parse::<usize>().unwrap().min(n_total);
    let mm: usize = env("M", "16").parse().unwrap();
    let efc: usize = env("EFC", "200").parse().unwrap();
    let ef: usize = env("EF", "200").parse().unwrap();
    let k: usize = env("K", "10").parse().unwrap();

    let train: Vec<Vec<f32>> = read_f32(&format!("{dir}/train.bin"))
        .chunks_exact(full_dim)
        .take(n)
        .map(|r| r[..dim].to_vec())
        .collect();
    let nq = 200.min(nq_total);
    let queries: Vec<Vec<f32>> = read_f32(&format!("{dir}/test.bin"))
        .chunks_exact(full_dim)
        .take(nq)
        .map(|r| r[..dim].to_vec())
        .collect();
    println!("corpus {n} x {dim}  M={mm}(m0={}) efc={efc} ef={ef} k={k}  {nq} queries", mm * 2);

    // Real graph, reordered (the shipped locality).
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
    )
    .reorder_for_locality();
    println!("build+reorder {:.0}s", t.elapsed().as_secs_f64());
    let start = index.entry_point().unwrap();

    // SQ8 codes (768 B/node), indexed by the reordered node id — the real navigable representation.
    let mut lo = vec![f32::INFINITY; dim];
    let mut hi = vec![f32::NEG_INFINITY; dim];
    for nid in 0..n {
        for (d, &x) in index.embedding_of(nid).iter().enumerate() {
            lo[d] = lo[d].min(x);
            hi[d] = hi[d].max(x);
        }
    }
    let scale: Vec<f32> = (0..dim).map(|d| ((hi[d] - lo[d]) / 255.0).max(1e-12)).collect();
    let mut codes: Vec<u8> = vec![0u8; n * dim];
    for nid in 0..n {
        let e = index.embedding_of(nid);
        for d in 0..dim {
            codes[nid * dim + d] = (((e[d] - lo[d]) / scale[d]).round().clamp(0.0, 255.0)) as u8;
        }
    }

    // CONTIG: each node's neighbours' codes packed into one run, in neighbour order.
    let mut starts = vec![0usize; n];
    let mut contig: Vec<u8> = Vec::new();
    for nid in 0..n {
        starts[nid] = contig.len() / dim;
        for &nb in index.neighbors_l0(nid) {
            let off = nb as usize * dim;
            contig.extend_from_slice(&codes[off..off + dim]);
        }
    }
    let contig_gb = contig.len() as f64 / (1u64 << 30) as f64;
    let codes_gb = codes.len() as f64 / (1u64 << 30) as f64;

    // Run both walks. Identical codes ⇒ identical scores ⇒ identical results (asserted).
    let run = |scatter: bool| -> (f64, Vec<Vec<usize>>) {
        let t = Instant::now();
        let mut all = Vec::with_capacity(nq);
        for q in &queries {
            let res = walk(&index, start, ef, k, n, |c, i, nb| {
                let code = if scatter {
                    &codes[nb * dim..nb * dim + dim]
                } else {
                    let base = (starts[c] + i) * dim;
                    &contig[base..base + dim]
                };
                sq8_asymmetric_dot_simd(q, code, &lo, &scale)
            });
            all.push(res);
        }
        (t.elapsed().as_secs_f64(), all)
    };

    // CEILING: the SQ8 score depends only on the neighbour (not the path), so precompute every
    // neighbour distance UNTIMED, then time the walk doing a near-free `d[nb]` array lookup. That
    // isolates pure heap+nav overhead — and `total_scatter / total_precomp` is the HARD CAP on any
    // distance-kernel optimization (FastScan included): it never touches the heap/nav half.
    let run_precomp = || -> (f64, Vec<Vec<usize>>) {
        let mut all = Vec::with_capacity(nq);
        let mut secs = 0.0f64;
        let mut d = vec![0f32; n];
        for q in &queries {
            for nb in 0..n {
                d[nb] = sq8_asymmetric_dot_simd(q, &codes[nb * dim..nb * dim + dim], &lo, &scale);
            }
            let t = Instant::now();
            let res = walk(&index, start, ef, k, n, |_c, _i, nb| d[nb]);
            secs += t.elapsed().as_secs_f64();
            all.push(res);
        }
        (secs, all)
    };

    // warm
    black_box(run(true));
    let (t_scatter, r_scatter) = run(true);
    let (t_contig, r_contig) = run(false);
    let (t_ceil, r_ceil) = run_precomp();

    assert_eq!(r_scatter, r_contig, "walks diverged — not a matched-work comparison");
    assert_eq!(r_scatter, r_ceil, "precomp walk diverged — ceiling not comparable");
    let qps = |secs: f64| nq as f64 / secs;
    println!("\nresults identical across both walks ✓  (matched work, matched recall)\n");
    println!("{:>9} {:>10} {:>12}", "layout", "QPS", "vs SCATTER");
    println!("{:>9} {:>10.0} {:>12}", "SCATTER", qps(t_scatter), "1.00");
    println!(
        "{:>9} {:>10.0} {:>12.2}x",
        "CONTIG",
        qps(t_contig),
        t_scatter / t_contig
    );
    println!(
        "{:>9} {:>10.0} {:>12.2}x  <- CEILING (distance→0; pure heap/nav)",
        "PRECOMP",
        qps(t_ceil),
        t_scatter / t_ceil
    );
    let dist_frac = 1.0 - t_ceil / t_scatter;
    println!(
        "\ndistance step = {:.0}% of the query; heap/nav = {:.0}%.  No distance kernel (FastScan or\n\
         otherwise) can beat the {:.2}x ceiling — that is the cap Phase 1 would be chasing.",
        dist_frac * 100.0,
        (1.0 - dist_frac) * 100.0,
        t_scatter / t_ceil
    );
    println!(
        "\nCONTIG buffer: {contig_gb:.2} GB vs codes {codes_gb:.2} GB  (SQ8 {dim} B/code, m0={})",
        mm * 2
    );
    println!(
        "\nNET QPS ratio is the end-to-end SymphonyQG win at this operating point (heap+nav diluted\n\
         the isolated 2.1–2.5x distance-step win). SQ8/768 B is the LARGE-code case (biggest distance\n\
         fraction ⇒ optimistic); a compact 1-bit code would show a smaller net win but far less memory."
    );
}
