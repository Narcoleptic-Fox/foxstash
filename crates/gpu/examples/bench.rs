//! End-to-end GpuFlatIndex QPS (with on-device top-k) vs corpus size, on real 768-d vectors.
//! Run: VECS_DIR=<dir with train.bin/test.bin/meta.txt> cargo run -p foxstash-gpu --example bench --release
use foxstash_gpu::GpuFlatIndex;
use std::time::Instant;

fn read_f32(p: &str) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn main() {
    let dir = std::env::var("VECS_DIR").unwrap();
    let m: Vec<usize> = std::fs::read_to_string(format!("{dir}/meta.txt")).unwrap()
        .split_whitespace().map(|x| x.parse().unwrap()).collect();
    let (dim, k) = (m[1], 10usize);
    let train = read_f32(&format!("{dir}/train.bin"));
    let qs: Vec<Vec<f32>> = read_f32(&format!("{dir}/test.bin"))[..200 * dim]
        .chunks_exact(dim).map(|r| r.to_vec()).collect();
    let sizes: Vec<usize> = std::env::var("SIZES").unwrap_or("20000,50000,100000,200000".into())
        .split(',').map(|s| s.parse().unwrap()).collect();
    println!("{:>9} {:>14} {:>10}", "N", "end2end QPS", "recall");
    for n in sizes {
        let vecs: Vec<Vec<f32>> = train[..n * dim].chunks_exact(dim).map(|r| r.to_vec()).collect();
        let ids: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        let idx = GpuFlatIndex::build(&vecs, ids);
        let _ = idx.search_batch(&qs, k); // warm
        let t = Instant::now();
        let res = idx.search_batch(&qs, k);
        let qps = qs.len() as f64 / t.elapsed().as_secs_f64();
        // recall vs exact f32
        let mut hits = 0;
        for (qi, q) in qs.iter().enumerate() {
            let mut ex: Vec<(f32, usize)> = (0..n).map(|i| (q.iter().zip(&vecs[i]).map(|(a,b)| a*b).sum::<f32>(), i)).collect();
            ex.sort_by(|a,b| b.0.total_cmp(&a.0));
            let truth: std::collections::HashSet<usize> = ex.iter().take(k).map(|&(_,i)| i).collect();
            let got: std::collections::HashSet<usize> = res[qi].iter().map(|r| r.id.parse().unwrap()).collect();
            hits += truth.intersection(&got).count();
        }
        println!("{n:>9} {qps:>14.0} {:>10.4}", hits as f64 / (qs.len()*k) as f64);
    }
}
