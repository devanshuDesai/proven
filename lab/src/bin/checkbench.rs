//! What a segment's read checks cost a search: the same segment searched with its checks and
//! without them (the same bytes read as `PROVEN08`, which checks nothing: its first word written
//! in place between passes), in one process, the two alternated (A B B A, `--rounds` times),
//! unfiltered and under a filter that keeps one row in F (at random), at some lists or every list
//! (probes 0, which proves). Each case also says its recall (against the true 10 nearest kept
//! rows) and that both return the same rows. A case's lists may be given as a recall to reach
//! (`r0.95`): the fewest that reach it, found first.
//!
//! `--only on|off` runs one side alone (for a profiler); `--save FILE` / `--load FILE` keep a
//! segment of these rows (built with `check_sums`) between runs.
//!
//! Usage: checkbench <dataset dir> [--cases none:64,none:256,none:r0.95,none:0,10:r0.95,10:0,100:r0.95,100:0]
//!        [--nq 1000] [--k 10] [--tail 0.5] [--rounds 5] [--only on|off] [--norecall] [--save FILE | --load FILE]

use memmap2::Mmap;
use calipers::{build, BuildOptions, Hit, Metric, Scratch, Segment, Tail, Tolerance};
use rayon::prelude::*;
use std::{env, fs, fs::File, path::Path, time::Instant};

fn floats(m: &[u8]) -> &[f32] {
    // SAFETY: page-aligned (or Vec-allocated) bytes of little-endian f32s.
    unsafe { std::slice::from_raw_parts(m.as_ptr().cast::<f32>(), m.len() / 4) }
}

/// The bytes in a buffer aligned to 8 (a segment with read checks is read from one).
fn aligned(bytes: &[u8]) -> Vec<u64> {
    let mut w = vec![0u64; bytes.len().div_ceil(8)];
    // SAFETY: the words hold the bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), w.as_mut_ptr().cast::<u8>(), bytes.len()) };
    w
}

fn view(w: &[u64], len: usize) -> &[u8] {
    // SAFETY: the words' bytes.
    unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), len) }
}

fn sqdist(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64) * (x as f64 - y as f64)).sum()
}

/// One row in `every` at random (a fixed hash of the row), as bits; None for every row.
fn filter(n: usize, every: Option<u64>) -> Option<Vec<u64>> {
    let every = every?;
    let mut bits = vec![0u64; n.div_ceil(64)];
    for r in 0..n {
        let mut x = (r as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        if (x ^ (x >> 31)) % every == 0 {
            bits[r / 64] |= 1 << (r % 64);
        }
    }
    Some(bits)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let opt = |name: &str, default: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone()).unwrap_or(default.into());
    let dir = Path::new(&args[1]);
    let (k, nq, rounds): (usize, usize, usize) = (opt("--k", "10").parse().unwrap(), opt("--nq", "1000").parse().unwrap(), opt("--rounds", "5").parse().unwrap());
    let tail: f64 = opt("--tail", "0.5").parse().unwrap();
    let only = opt("--only", "");
    // (no recall: for a profiler, which should see the searches timed and nothing else)
    let norecall = args.iter().any(|a| a == "--norecall");
    let meta = fs::read_to_string(dir.join("meta.json")).unwrap();
    let num = |key: &str| -> usize { meta.split(&format!("\"{key}\": ")).nth(1).unwrap().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap() };
    let (n, d, gt_k) = (num("n"), num("d"), num("gt_k"));
    // SAFETY: a read-only map of a file nothing rewrites while the lab runs.
    let base = unsafe { Mmap::map(&File::open(dir.join("base.f32")).unwrap()).unwrap() };
    let (base, queries, gt) = (floats(&base), fs::read(dir.join("queries.f32")).unwrap(), fs::read(dir.join("gt.i32")).unwrap());
    let queries = floats(&queries);
    let gt: Vec<i32> = gt.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
    let nq = nq.min(queries.len() / d);

    let t = Instant::now();
    let bytes = match args.iter().position(|a| a == "--load") {
        Some(i) => fs::read(&args[i + 1]).unwrap(),
        None => {
            let mut o = BuildOptions::default();
            o.metric = Metric::Cosine; // (as pg_calipers builds it; the rows are unit vectors)
            let ids: Vec<u64> = (0..n as u64).collect();
            build(base, d, &ids, &o).unwrap()
        }
    };
    if let Some(i) = args.iter().position(|a| a == "--save") {
        fs::write(&args[i + 1], &bytes).unwrap();
    }
    let len = bytes.len();
    let mut words = aligned(&bytes);
    drop(bytes);
    // Both sides read the same bytes, so neither gains from where its copy happens to lie (two
    // copies gave overheads a few points apart from one process to the next): with its checks
    // under the read checks' magic, without them under the same layout's without checks (PROVEN08
    // for PROVEN09, PROVEN06 for PROVEN07, which check nothing), written in place, the segment
    // opened again at each switch (which reads a few KB).
    let checked = words[0];
    let unchecked = u64::from_le_bytes(if checked == u64::from_le_bytes(*b"PROVEN07") { *b"PROVEN06" } else { *b"PROVEN08" });
    macro_rules! open {
        ($on:expr) => {{
            words[0] = if $on { checked } else { unchecked };
            Segment::from_bytes(view(&words, len)).unwrap()
        }};
    }
    {
        let on = open!(true);
        assert!(on.checked());
        println!("segment n={n} d={d} lists={} kind={:?} bytes_per_row={:.0} ready_s={:.1}", on.lists(), on.check_kind(), len as f64 / n as f64, t.elapsed().as_secs_f64());
    }
    let lists = open!(false).lists();

    // A case is F:P, F the filter (none, or one row in F kept) and P the lists (0 every list), or
    // rX: the fewest lists that find a share X of the true k (found by halving, without checks).
    let cases: Vec<(Option<u64>, String)> = opt("--cases", "none:64,none:256,none:r0.95,none:0,10:r0.95,10:0,100:r0.95,100:0")
        .split(',')
        .map(|c| {
            let (f, p) = c.split_once(':').unwrap();
            (if f == "none" { None } else { Some(f.parse().unwrap()) }, p.to_string())
        })
        .collect();
    let q = |i: usize| &queries[i * d..][..d];
    let search = |seg: &Segment, i: usize, probes: usize, include: Option<&[u64]>, s: &mut Scratch| -> Vec<Hit> {
        seg.search_with(q(i), k, probes, Tolerance::default(), include, Tail::from(if probes == 0 { 1.0 } else { tail }), s)
    };
    // the host's part: the returned rows scored, the best k
    let best = |hits: &[Hit], i: usize| -> Vec<u64> {
        let mut scored: Vec<(f64, u64)> = hits.iter().map(|h| (sqdist(&base[h.id as usize * d..][..d], q(i)), h.id)).collect();
        scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
        scored.into_iter().take(k).map(|s| s.1).collect()
    };
    let mut truths: Vec<(Option<u64>, Vec<Vec<u64>>)> = Vec::new();
    for &(every, ref spec) in &cases {
        let bits = filter(n, every);
        let include = bits.as_deref();
        let (mut s_on, mut s_off) = (Scratch::default(), Scratch::default());
        // Without checks: the truth, the lists, and the answers the checked side must match.
        let (probes, plain) = {
            let off = open!(false);
            if !truths.iter().any(|t| t.0 == every) && !norecall {
                // the true k nearest kept rows: a search of every list, which proves, scored
                let truth: Vec<Vec<u64>> = match every {
                    None => (0..nq).map(|i| gt[i * gt_k..][..k].iter().map(|&r| r as u64).collect()).collect(),
                    Some(_) => (0..nq).into_par_iter().map(|i| best(&search(&off, i, 0, include, &mut Scratch::default()), i)).collect(),
                };
                truths.push((every, truth));
            }
            let none = Vec::new();
            let truth = truths.iter().find(|t| t.0 == every).map_or(&none, |t| &t.1);
            let recall_at = |probes: usize| -> f64 {
                let found: usize = (0..nq).into_par_iter().map(|i| best(&search(&off, i, probes, include, &mut Scratch::default()), i).iter().filter(|id| truth[i].contains(id)).count()).sum();
                found as f64 / (nq * k) as f64
            };
            let probes: usize = match spec.strip_prefix('r') {
                None => spec.parse().unwrap(),
                Some(x) => {
                    let x: f64 = x.parse().unwrap();
                    let (mut lo, mut hi) = (1usize, lists);
                    while hi - lo > (lo / 32).max(1) {
                        let mid = ((lo as f64 * hi as f64).sqrt() as usize).clamp(lo + 1, hi - 1);
                        if recall_at(mid) >= x { hi = mid } else { lo = mid }
                    }
                    hi
                }
            };
            // (warms this side too)
            let plain: Vec<Vec<Hit>> = (0..nq).map(|i| search(&off, i, probes, include, &mut s_off)).collect();
            (probes, plain)
        };
        let name = format!("filter={} probes={probes}", every.map_or("none".to_string(), |e| format!("1/{e}")));
        // (warm the checked side; its answers must be the same, and no damage reported)
        let (mut found, mut differ) = (0, 0);
        if only != "off" {
            let on = open!(true);
            let truth = truths.iter().find(|t| t.0 == every).map(|t| &t.1);
            for i in 0..nq {
                let a = search(&on, i, probes, include, &mut s_on);
                assert!(s_on.damage().is_none(), "{name}: damage reported on good bytes: {:?}", s_on.damage());
                differ += (a != plain[i]) as usize;
                if let Some(truth) = truth {
                    found += best(&a, i).iter().filter(|id| truth[i].contains(id)).count();
                }
            }
        }
        let recall = found as f64 / (nq * k) as f64;
        let mut timed = |on: bool, s: &mut Scratch| -> f64 {
            let seg = open!(on);
            // (a segment's first search makes its f16 basis, once: not timed)
            std::hint::black_box(search(&seg, 0, probes, include, &mut Scratch::default()));
            let t = Instant::now();
            for i in 0..nq {
                std::hint::black_box(search(&seg, i, probes, include, s));
            }
            t.elapsed().as_secs_f64() * 1e3 / nq as f64
        };
        if !only.is_empty() {
            let ms: Vec<f64> = (0..rounds).map(|_| if only == "on" { timed(true, &mut s_on) } else { timed(false, &mut s_off) }).collect();
            println!("{name} recall={recall:.4} only={only} ms={:.4} rounds={ms:.4?}", ms.iter().sum::<f64>() / rounds as f64);
            continue;
        }
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for _ in 0..rounds {
            a.push(timed(true, &mut s_on));
            b.push(timed(false, &mut s_off));
            b.push(timed(false, &mut s_off));
            a.push(timed(true, &mut s_on));
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let (ma, mb) = (mean(&a), mean(&b));
        // (each round's own ratio, as the pairs were run side by side: their median)
        let round: Vec<f64> = a.chunks(2).zip(b.chunks(2)).map(|(a, b)| (a[0] + a[1]) / (b[0] + b[1])).collect();
        let mut ratios = round.clone();
        ratios.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let passes = (nq * (1 + 2 * rounds)) as f64;
        println!(
            "{name} recall={recall:.4} differ={differ} checked_kb={:.1} on_ms={ma:.4} off_ms={mb:.4} overhead_ms={:.4} overhead={:+.1}% median_round={:+.1}% swept={:.0} outlasted={:.0} finished={:.1} rounds={:?}",
            s_on.checked as f64 / 1024.0 / passes,
            ma - mb,
            100.0 * (ma / mb - 1.0),
            100.0 * (ratios[ratios.len() / 2] - 1.0),
            s_off.swept as f64 / passes,
            s_off.outlasted as f64 / passes,
            s_off.finished as f64 / passes,
            round.iter().map(|x| (1000.0 * (x - 1.0)).round() / 10.0).collect::<Vec<_>>(),
        );
    }
}
