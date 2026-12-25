//! leanbench <dir> --lists N --probes a,b --k 10 --nq 200 --reps 3: microseconds a query per probe count
//!
//! The metric is meta.json's ("cos" builds for cosine). With --queries the queries are the first
//! nq of queries.f32 (else rows of the base, as before), and with --recall their recall at k is
//! scored against gt.i32 once per probe count, outside the timed passes (the returned rows rescored
//! with exact distances). --save FILE writes the built segment, --load FILE reads one instead of
//! building (no base.f32 is read unless queries or recall need it). --old views a segment with
//! read checks (PROVEN09, PROVEN07) as without them (PROVEN08, PROVEN06): the same bytes. A build
//! keeps read checks by CRC-32C; --sums gives the rows, sketches and centres sums instead,
//! --no-checks none. Each probe count's line says the bytes a search checked; built with the
//! `pages` feature, also the bytes and 4 KiB pages of the segment each search read.
use calipers::{build, BuildOptions, Metric, Scratch, Segment, Tail, Tolerance};
use std::io::Read;

fn floats(path: &std::path::Path) -> Vec<f32> {
    let mut f = std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let len = f.metadata().unwrap().len() as usize;
    let mut v = vec![0f32; len / 4];
    // SAFETY: the floats' bytes.
    f.read_exact(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), len / 4 * 4) }).unwrap();
    v
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |name: &str, default: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone()).unwrap_or(default.into());
    let flag = |name: &str| args.iter().any(|a| a == name);
    let dir = std::path::Path::new(&args[1]);
    let meta = std::fs::read_to_string(dir.join("meta.json")).unwrap();
    let d: usize = meta.split("\"d\": ").nth(1).unwrap().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap();
    let metric = if meta.contains("\"metric\": \"cos\"") { Metric::Cosine } else { Metric::L2 };
    let (queries, recall) = (flag("--queries"), flag("--recall"));
    let load = opt("--load", "");
    let rows: Vec<f32> = if load.is_empty() || !queries || recall { floats(&dir.join("base.f32")) } else { Vec::new() };
    let mut words: Vec<u64> = if load.is_empty() {
        let n = rows.len() / d;
        let mut o = BuildOptions::default();
        o.lists = opt("--lists", "0").parse().unwrap();
        o.metric = metric;
        o.checks = !flag("--no-checks");
        o.check_sums = flag("--sums");
        let ids: Vec<u64> = (0..n as u64).collect();
        let t = std::time::Instant::now();
        let bytes = build(&rows, d, &ids, &o).unwrap();
        eprintln!("built {} bytes in {:.1} s", bytes.len(), t.elapsed().as_secs_f64());
        let save = opt("--save", "");
        if !save.is_empty() {
            std::fs::write(&save, &bytes).unwrap();
        }
        let mut words = vec![0u64; bytes.len().div_ceil(8)];
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
        words
    } else {
        let mut f = std::fs::File::open(&load).unwrap();
        let len = f.metadata().unwrap().len() as usize;
        let mut words = vec![0u64; len.div_ceil(8)];
        f.read_exact(unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), len) }).unwrap();
        words
    };
    if flag("--old") {
        // (the same layout without read checks: PROVEN09's is PROVEN08, PROVEN07's PROVEN06)
        if words[0] == u64::from_le_bytes(*b"PROVEN09") {
            words[0] = u64::from_le_bytes(*b"PROVEN08");
        } else if words[0] == u64::from_le_bytes(*b"PROVEN07") {
            words[0] = u64::from_le_bytes(*b"PROVEN06");
        }
    }
    let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
    let n = seg.rows();
    let k: usize = opt("--k", "10").parse().unwrap();
    let nq: usize = opt("--nq", "200").parse().unwrap();
    let reps: usize = opt("--reps", "3").parse().unwrap();
    let tail: f64 = opt("--tail", "0.5").parse().unwrap();
    let probes: Vec<usize> = opt("--probes", "8,64").split(',').map(|s| s.parse().unwrap()).collect();
    let mut s = Scratch::default();
    let qrows: Vec<f32> = if queries { floats(&dir.join("queries.f32"))[..nq * d].to_vec() } else { (0..nq).flat_map(|i| rows[((i * 7919 + 3) % n) * d..][..d].iter().copied()).collect() };
    let query = |i: usize| &qrows[i * d..][..d];
    let tails = Tail { share: tail, hedge: 0.4, half_basis: true, short_basis: false };
    for &p in &probes {
        if recall {
            // (once, untimed: the rows handed back rescored, the k nearest of them against the truth)
            let gt: Vec<i32> = std::fs::read(dir.join("gt.i32")).unwrap().chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
            let gt_k = gt.len() / (std::fs::metadata(dir.join("queries.f32")).unwrap().len() as usize / 4 / d);
            let unit = |v: &[f32]| { let l = v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt(); v.iter().map(|&x| x as f64 / if metric == Metric::Cosine { l } else { 1.0 }).collect::<Vec<f64>>() };
            let mut found = 0;
            for i in 0..nq {
                let q = unit(query(i));
                let hits = seg.search_with(query(i), k, p, Tolerance::default(), None, tails, &mut s);
                let mut scored: Vec<(f64, u64)> = hits.iter().filter(|h| h.upper.is_finite()).map(|h| (unit(&rows[h.id as usize * d..][..d]).iter().zip(&q).map(|(a, b)| (a - b) * (a - b)).sum::<f64>(), h.id)).collect();
                scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let truth = &gt[i * gt_k..][..k];
                found += scored.iter().take(k).filter(|h| truth.contains(&(h.1 as i32))).count();
            }
            println!("probes {p}: recall@{k} {:.4}", found as f64 / (nq * k) as f64);
        }
        let mut times = Vec::new();
        let mut hits = 0;
        for _ in 0..reps {
            s.swept = 0; s.outlasted = 0; s.finished = 0; s.passed = 0; s.checked = 0; hits = 0;
            let t = std::time::Instant::now();
            for i in 0..nq { hits += seg.search_with(query(i), k, p, Tolerance::default(), None, tails, &mut s).len(); }
            times.push(t.elapsed().as_secs_f64() * 1e6 / nq as f64);
        }
        let best = times.iter().fold(f64::INFINITY, |m, &t| m.min(t));
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(s.damage().is_none(), "{}", s.damage().unwrap());
        println!("lists {} probes {p}: {best:.1} us/q (median of reps {:.1})  swept {} outlasted {} finished {} passed {} hits {} checked {} B", seg.lists(), times[times.len() / 2], s.swept / nq as u64, s.outlasted / nq as u64, s.finished / nq as u64, s.passed / nq as u64, hits / nq, s.checked / nq as u64);
        #[cfg(feature = "pages")]
        {
            // (untimed: the distinct bytes of the segment each search read, and their 4 KiB pages)
            let (mut read, mut pages) = (0usize, 0usize);
            calipers::touched();
            for i in 0..nq {
                seg.search_with(query(i), k, p, Tolerance::default(), None, tails, &mut s);
                let mut t = calipers::touched();
                t.sort_unstable();
                let mut end = 0;
                let mut page_set = std::collections::HashSet::new();
                for (at, len) in t {
                    if len == 0 { continue; }
                    (at / 4096..=(at + len - 1) / 4096).for_each(|pg| { page_set.insert(pg); });
                    let from = at.max(end);
                    if at + len > from { read += at + len - from; }
                    end = end.max(at + len);
                }
                pages += page_set.len();
            }
            println!("  read {} B in {} pages a search", read / nq, pages / nq);
        }
    }
}
