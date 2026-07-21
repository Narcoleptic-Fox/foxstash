//! Validate the pure-Rust `PcaProjection` against the numpy LeanVec probe on coco.
//!
//! The numpy probe (exact SVD) gave, on coco/nomic, pool=1000 pool-recall: d=256 → 0.9867,
//! d=384 → 0.9981, d=512 → 0.9997, d=768 → 1.0000. This runs the SAME experiment through the
//! randomized-SVD Rust module. If the recall curve matches (~±0.002), the numerics are right and
//! the module is ready to wire into the index.
//!
//! Brute-force top-`pool` in projected space, then rerank by TRUE 768-d cosine (unit vectors ⇒
//! IP == cosine). Recall vs the dataset's real 100-NN ground truth.
//!
//! Env: VECS_DIR (required)  DPROJ=256,384,512,768  POOL=1000
//! Run: VECS_DIR=<dir> cargo run -p foxstash-benches --example projection_probe --release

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
    let pool: usize = std::env::var("POOL")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1000);
    let dprojs: Vec<usize> = std::env::var("DPROJ")
        .unwrap_or_else(|_| "256,384,512,768".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();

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
    let sample: Vec<Vec<f32>> = train.iter().step_by((n / 60000).max(1)).cloned().collect();
    println!(
        "{n} x {dim}, {nq} q, pool={pool} | PCA sample {}\n",
        sample.len()
    );
    println!("numpy exact-SVD reference @pool1000: 256=0.9867 384=0.9981 512=0.9997 768=1.0000\n");
    println!(
        "{:>5}{:>10}{:>12}{:>12}",
        "d'", "fit s", "pool_rec", "final_rec"
    );

    for &dp in &dprojs {
        let t = Instant::now();
        let pca = PcaProjection::fit(&sample, dp, 7);
        let fit_s = t.elapsed().as_secs_f64();
        let tp: Vec<Vec<f32>> = train.iter().map(|x| pca.project_base(x)).collect();
        let (mut pr, mut fr) = (0usize, 0usize);
        for (q, gt) in queries.iter().zip(&truth) {
            let qp = pca.project_query(q);
            let mut scored: Vec<(f32, usize)> = (0..n).map(|i| (dot(&tp[i], &qp), i)).collect();
            scored.select_nth_unstable_by(pool - 1, |a, b| b.0.total_cmp(&a.0));
            let cand: Vec<usize> = scored[..pool].iter().map(|&(_, i)| i).collect();
            pr += cand.iter().filter(|i| gt.contains(i)).count();
            // rerank the pool by true cosine
            let mut rr: Vec<(f32, usize)> = cand.iter().map(|&i| (dot(&train[i], q), i)).collect();
            rr.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
            fr += rr[..k].iter().filter(|(_, i)| gt.contains(i)).count();
        }
        println!(
            "{dp:>5}{fit_s:>10.1}{:>12.4}{:>12.4}",
            pr as f64 / (nq * k) as f64,
            fr as f64 / (nq * k) as f64
        );
    }
    println!("\nmatch the reference row ⇒ the randomized-SVD Rust PCA is numerically sound.");
}
