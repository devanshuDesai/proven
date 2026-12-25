//! Searches a segment a host already made (a pg_calipers cache file, say), as that host would: no
//! build, no ground truth, only the kernel's time and counts, and optionally every result written
//! out so that two builds of the kernel can be compared bit for bit.
//!
//! Usage: seglab <segment file> <queries.f32> [--d 768] [--trailer 16] [--cosine-tol] [--k 10]
//!        [--nq 300] [--probes 16,512,2048] [--tail 0.5] [--hedge 0.25] [--passes 3] [--dump FILE] [--each]

use memmap2::Mmap;
use calipers::{Scratch, Segment, Tail, Tolerance};
use std::{env, fs, fs::File, io::Write, time::Instant};

fn main() {
    let args: Vec<String> = env::args().collect();
    let opt = |name: &str, default: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone()).unwrap_or(default.into());
    let flag = |name: &str| args.iter().any(|a| a == name);
    // SAFETY: a read-only map of a file nothing rewrites while the lab runs.
    let map = unsafe { Mmap::map(&File::open(&args[1]).unwrap()).unwrap() };
    let trailer: usize = opt("--trailer", "16").parse().unwrap();
    let seg = Segment::from_bytes(&map[..map.len() - trailer]).unwrap();
    let d: usize = opt("--d", "768").parse().unwrap();
    let raw = fs::read(&args[2]).unwrap();
    let queries: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let (k, nq, tail, passes): (usize, usize, f64, usize) = (opt("--k", "10").parse().unwrap(), opt("--nq", "300").parse().unwrap(), opt("--tail", "0.5").parse().unwrap(), opt("--passes", "3").parse().unwrap());
    let hedge: Option<f64> = args.iter().position(|a| a == "--hedge").map(|i| args[i + 1].parse().unwrap());
    // pg_calipers's tolerance for a cosine order: four times what pgvector's float4 sums can be off by
    let tol = if flag("--cosine-tol") { Tolerance { relative: 0.0, absolute: 4.0 * (d as f64 + 8.0) / (1u64 << 24) as f64 } } else { Tolerance::default() };
    let mut dump = args.iter().position(|a| a == "--dump").map(|i| std::io::BufWriter::new(File::create(&args[i + 1]).unwrap()));
    println!("rows={} lists={}", seg.rows(), seg.lists());
    for probes in opt("--probes", "16,512,2048").split(',').map(|s| s.parse::<usize>().unwrap()) {
        let t = if probes == 0 { 1.0 } else { tail };
        let mut best = vec![f64::INFINITY; nq];
        let mut scratch = Scratch::default();
        let mut each = vec![(0u64, 0u64, 0u64, 0u64); nq];
        for pass in 0..=passes {
            for qi in 0..nq {
                let q = &queries[qi * d..][..d];
                let mut s = Scratch::default();
                let before = (s.swept, s.passed, s.outlasted, s.finished);
                let start = Instant::now();
                let hits = seg.search_with(q, k, probes, tol, None, hedge.map_or(Tail::from(t), |hedge| Tail { hedge, ..Tail::from(t) }), &mut s);
                let took = start.elapsed().as_secs_f64() * 1e3;
                each[qi] = (s.swept - before.0, s.passed - before.1, s.outlasted - before.2, s.finished - before.3);
                if pass == 0 {
                    if let Some(f) = dump.as_mut() {
                        for h in &hits {
                            writeln!(f, "{probes} {qi} {} {:016x} {:016x}", h.id, h.lower.to_bits(), h.upper.to_bits()).unwrap();
                        }
                    }
                    continue;
                }
                best[qi] = best[qi].min(took);
                if pass == 1 {
                    scratch.swept += s.swept;
                    scratch.passed += s.passed;
                    scratch.outlasted += s.outlasted;
                    scratch.finished += s.finished;
                }
            }
        }
        if flag("--each") {
            for qi in 0..nq {
                println!("  q{qi} ms={:.3} swept={} passed={} outlasted={} finished={}", best[qi], each[qi].0, each[qi].1, each[qi].2, each[qi].3);
            }
        }
        let mut ms = best.clone();
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = nq as f64;
        println!(
            "probes={probes} tail={t} ms_median={:.3} ms_mean={:.3} ms_p95={:.3} ms_max={:.3} swept={:.0} passed={:.0} outlasted={:.0} finished={:.1}",
            ms[nq / 2],
            ms.iter().sum::<f64>() / n,
            ms[nq * 95 / 100],
            ms[nq - 1],
            scratch.swept as f64 / n,
            scratch.passed as f64 / n,
            scratch.outlasted as f64 / n,
            scratch.finished as f64 / n
        );
    }
}
