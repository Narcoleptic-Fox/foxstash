//! Phase 0 for SymphonyQG: is the *load-bearing* assumption true — that co-locating a node's
//! neighbours' quantized codes contiguously (so the walk reads them as ONE sequential run) cuts
//! DRAM traffic enough to matter, on real 768-d data?
//!
//! The honest version of the question. foxstash is bandwidth-bound (Vamana lost because topology
//! isn't the wall — bytes-per-visit is), AND it ALREADY reorders the graph for locality
//! (`reorder_for_locality`), which clusters neighbours so `codes[neighbour_id]` gathers are already
//! semi-sequential. So SymphonyQG's marginal win is NOT "scattered → contiguous" — it is
//! "already-reordered scattered → fully contiguous". This probe measures exactly that, three ways:
//!
//!   RAW    : neighbours gathered from `codes[nb]` in BUILD order (no locality)   — worst case
//!   REORD  : neighbours gathered from `codes[nb]` after reorder_for_locality     — what ships today
//!   CONTIG : neighbours' codes copied into one contiguous per-node run           — SymphonyQG layout
//!
//! The decider is REORD → CONTIG. If CONTIG is much faster, the co-located layout has real headroom
//! and the ~5-week build is justified. If REORD ≈ CONTIG, reorder already captured the locality and
//! SymphonyQG buys little here — stop, exactly like Vamana. The kernel and code bytes are IDENTICAL
//! across the three passes, so the only variable is the memory access pattern.
//!
//! Also reports CONTIG's memory multiplier (codes are duplicated once per in-edge = avg degree).
//!
//! Env: VECS_DIR (required, a dumped 768-d corpus)  CODE_BYTES=384 (tr4≈384, rabitq1≈96, sq8=768)
//!      M=32  EFC=200  N=0 (0 = all)
//! Run: VECS_DIR=<dir> CODE_BYTES=384 cargo run -p foxstash-benches --example neighbor_locality_probe --release

use foxstash_core::index::hnsw::{DistanceMetric, HNSWConfig, HNSWIndex, Storage};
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

/// A tiny xorshift so codes/query are deterministic without pulling rand into a timing loop.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn byte(&mut self) -> u8 {
        (self.next() >> 24) as u8
    }
    fn f32(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Sum all neighbour distances, gathering each neighbour's code from `codes[nb]` (scattered).
fn scatter_pass(
    neighbours: &[Vec<u32>],
    codes: &[u8],
    cb: usize,
    query: &[f32],
    order: &[usize],
) -> (f64, u64) {
    let mut acc = 0.0f32;
    let mut count = 0u64;
    let t = Instant::now();
    for &src in order {
        for &nb in &neighbours[src] {
            let off = nb as usize * cb;
            acc += foxstash_core::vector::simd::byte_uint_dot_simd(query, &codes[off..off + cb]);
            count += 1;
        }
    }
    black_box(acc);
    (t.elapsed().as_secs_f64(), count)
}

fn main() {
    let dir = std::env::var("VECS_DIR").expect("set VECS_DIR");
    let meta = std::fs::read_to_string(format!("{dir}/meta.txt")).expect("meta.txt");
    let m: Vec<usize> = meta.split_whitespace().map(|x| x.parse().unwrap()).collect();
    let (n_total, dim) = (m[0], m[1]);
    let cb: usize = env("CODE_BYTES", "384").parse().unwrap();
    let mm: usize = env("M", "32").parse().unwrap();
    let efc: usize = env("EFC", "200").parse().unwrap();
    let n_cap: usize = env("N", "0").parse().unwrap();
    let n = if n_cap == 0 { n_total } else { n_cap.min(n_total) };

    let train: Vec<Vec<f32>> = read_f32(&format!("{dir}/train.bin"))
        .chunks_exact(dim)
        .take(n)
        .map(|r| r.to_vec())
        .collect();
    println!("corpus {n} x {dim}  | code_bytes={cb}  M={mm} efc={efc}");

    // Build the real graph (F32 storage — only the neighbour STRUCTURE matters here), then reorder.
    let cfg = HNSWConfig {
        metric: DistanceMetric::Cosine,
        m: mm,
        m0: mm * 2,
        ef_construction: efc,
        storage: Storage::F32,
        rerank_candidates: 0,
        seed: Some(7),
        ..Default::default()
    };
    let t = Instant::now();
    let raw = HNSWIndex::build_parallel(train, cfg);
    println!("build {:.0}s", t.elapsed().as_secs_f64());
    let reordered = raw.reorder_for_locality();
    println!("reordered");

    let nbrs = |ix: &HNSWIndex| -> Vec<Vec<u32>> {
        (0..n).map(|i| ix.neighbors_l0(i).to_vec()).collect()
    };
    let n_raw = nbrs(&raw);
    let n_reord = nbrs(&reordered);
    let total_edges: u64 = n_raw.iter().map(|v| v.len() as u64).sum();
    let avg_deg = total_edges as f64 / n as f64;

    // Codes: content is irrelevant to timing (we measure the access pattern); size is not.
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let codes: Vec<u8> = (0..n * cb).map(|_| rng.byte()).collect();
    let query: Vec<f32> = (0..cb).map(|_| rng.f32()).collect();

    // CONTIG: per source node, its neighbours' codes packed into one run (SymphonyQG layout).
    // Built from the REORDERED neighbour lists — the fair baseline is the shipped graph.
    let mut contig: Vec<u8> = Vec::with_capacity(total_edges as usize * cb);
    let mut starts: Vec<usize> = Vec::with_capacity(n);
    for nb_list in &n_reord {
        starts.push(contig.len());
        for &nb in nb_list {
            let off = nb as usize * cb;
            contig.extend_from_slice(&codes[off..off + cb]);
        }
    }
    let order: Vec<usize> = (0..n).collect();

    // Warm the code array / TLB with one untimed reorder pass.
    black_box(scatter_pass(&n_reord, &codes, cb, &query, &order));

    let (t_raw, c) = scatter_pass(&n_raw, &codes, cb, &query, &order);
    let (t_reord, _) = scatter_pass(&n_reord, &codes, cb, &query, &order);
    // CONTIG pass: identical kernel, but every read is sequential inside a node's run.
    let (t_contig, _) = {
        let mut acc = 0.0f32;
        let t = Instant::now();
        for src in &order {
            let s = starts[*src];
            let deg = n_reord[*src].len();
            for i in 0..deg {
                let off = s + i * cb;
                acc += foxstash_core::vector::simd::byte_uint_dot_simd(&query, &contig[off..off + cb]);
            }
        }
        black_box(acc);
        (t.elapsed().as_secs_f64(), c)
    };

    let ns = |secs: f64| secs / c as f64 * 1e9;
    println!("\ntotal neighbour-distances: {c}  (avg degree {avg_deg:.1})\n");
    println!("{:>8} {:>12} {:>10}", "layout", "ns/dist", "vs REORD");
    println!("{:>8} {:>12.2} {:>10}", "RAW", ns(t_raw), "—");
    println!("{:>8} {:>12.2} {:>10.2}", "REORD", ns(t_reord), 1.0);
    println!(
        "{:>8} {:>12.2} {:>10.2}x",
        "CONTIG",
        ns(t_contig),
        t_reord / t_contig
    );

    let mem_mult = avg_deg; // each node's code is duplicated once per in-edge ≈ avg degree
    println!(
        "\nCONTIG memory multiplier ≈ {mem_mult:.1}x the code array ({} MB vs {} MB at {cb} B/code)",
        contig.len() / (1 << 20),
        codes.len() / (1 << 20)
    );
    println!(
        "\nDECIDER: REORD → CONTIG. Big speedup (and affordable memory) ⇒ SymphonyQG layout has\n\
         headroom, build it. REORD ≈ CONTIG ⇒ reorder already captured the locality, the ~5-week\n\
         co-located-layout build buys little on 768-d — stop here, like Vamana."
    );
}
