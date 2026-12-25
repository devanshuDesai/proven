//! The engine crate on a prepared dataset: build a segment from the raw vectors, search it, score
//! the returned rows the way a host would, and compare with the ground truth.
//!
//! With the `pages` feature, `--pages FILE` writes the segment's 8 KiB pages each query of the
//! first pass read, a line a query: probes, query number, pages. `--page-bytes 4096` counts the
//! pages of a map of the segment's file instead. Each probe count's line is then followed by one
//! of the pages a query read in the first pass: all of them, and those of row data (the rows'
//! codes and numbers at every level, in sections or in records), their mean and p95.
//!
//! `--unchecked` reads a segment with read checks as the same layout without them (the same
//! bytes, nothing checked), for what the checks cost.
//!
//! `--hits FILE` writes what each query of the first pass returned, a line a query: probes, query
//! number, then each hit's id, lower and upper bounds (as f64 bits), for comparing two segments'
//! answers bit for bit.
//!
//! `--fold N` folds the segment with no rows added N times, each into a new buffer (as a host
//! writes a fold into a new file), and says the least time and the fold's bytes a row and magic.
//!
//! With `--dims N` the rows and queries are cut to their first N coordinates and scaled to unit
//! length (a prefix of the embedding, as an index that codes fewer coordinates sees it), and
//! `--gt FILE` gives their true neighbours (i32, gt_k per query, as gt.i32).
//!
//! Usage: caliperslab <dataset dir> [--k 10] [--dims N --gt FILE] [--nq 200] [--probes 0,40,80] [--lists N] [--levels 128,128,256,256] [--bits 8,8,4,4] [--tail 1.0] [--hedge 0.4] [--half-basis 0|1] [--copies 0] [--sketch auto] [--rest 0.006] [--passes 1] [--order 1] [--records 1] [--save FILE | --load FILE] [--unchecked] [--hits FILE] [--fold N]

use memmap2::Mmap;
use calipers::{build, BuildOptions, Metric, Scratch, Segment, Tail, Tolerance};
use std::{env, fs, fs::File, path::Path, time::Instant};

fn floats(m: &[u8]) -> &[f32] {
    // SAFETY: page-aligned (or Vec-allocated, 4-aligned in practice) bytes of little-endian f32s.
    unsafe { std::slice::from_raw_parts(m.as_ptr().cast::<f32>(), m.len() / 4) }
}

/// (instructions retired, cycles) of this process so far. Wall time means little on a loaded
/// machine; these do not move with the load (the search is one thread, the others are asleep).
#[cfg(target_os = "macos")]
fn counters() -> (u64, u64) {
    unsafe extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
    }
    let mut info = [0u64; 64]; // rusage_info_v4: instructions and cycles are its 32nd and 33rd words
    // SAFETY: the buffer is larger than any rusage_info flavor.
    unsafe { proc_pid_rusage(std::process::id() as i32, 4, info.as_mut_ptr()) };
    (info[31], info[32])
}

/// Elsewhere not read (reported as 0): `perf stat` gives them on Linux.
#[cfg(not(target_os = "macos"))]
fn counters() -> (u64, u64) {
    (0, 0)
}

fn sqdist(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64) * (x as f64 - y as f64)).sum()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let opt = |name: &str, default: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone()).unwrap_or(default.into());
    let dir = Path::new(&args[1]);
    let (k, nq): (usize, usize) = (opt("--k", "10").parse().unwrap(), opt("--nq", "200").parse().unwrap());
    let meta = fs::read_to_string(dir.join("meta.json")).unwrap();
    let num = |key: &str| -> usize { meta.split(&format!("\"{key}\": ")).nth(1).unwrap().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap() };
    let (n, full, gt_k) = (num("n"), num("d"), num("gt_k"));
    // SAFETY: a read-only map of a file nothing rewrites while the lab runs.
    let base = unsafe { Mmap::map(&File::open(dir.join("base.f32")).unwrap()).unwrap() };
    let gt_file = opt("--gt", "");
    let (base, queries, gt) = (floats(&base), fs::read(dir.join("queries.f32")).unwrap(), fs::read(if gt_file.is_empty() { dir.join("gt.i32") } else { gt_file.into() }).unwrap());
    let queries = floats(&queries);
    let d: usize = opt("--dims", &full.to_string()).parse().unwrap();
    let cut = |x: &[f32]| -> Vec<f32> {
        x.chunks_exact(full).flat_map(|v| {
            let v = &v[..d];
            let len = v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
            v.iter().map(move |&x| (x as f64 / len) as f32)
        }).collect()
    };
    let (base_cut, queries_cut) = if d < full { (cut(base), cut(queries)) } else { (Vec::new(), Vec::new()) };
    let (base, queries) = if d < full { (&base_cut[..], &queries_cut[..]) } else { (base, queries) };
    let gt: Vec<i32> = gt.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();

    let mut o = BuildOptions::default();
    // The prepared cosine datasets are unit vectors already, so L2 on them ranks the same.
    o.metric = if meta.contains("\"cos\"") && args.iter().any(|a| a == "--cosine") { Metric::Cosine } else { Metric::L2 };
    o.lists = opt("--lists", "0").parse().unwrap();
    o.copies = opt("--copies", "0").parse().unwrap();
    o.rest = opt("--rest", "0.006").parse().unwrap();
    o.sketch = opt("--sketch", "auto").parse().ok(); // a number of coordinates, 0 for none; anything else lets the build choose
    o.levels = opt("--levels", "").split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
    o.order = opt("--order", "1") != "0";
    o.records = opt("--records", "1") != "0";
    o.bits = opt("--bits", "").split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
    let ids: Vec<u64> = (0..n as u64).collect();
    let t = Instant::now();
    let mut bytes = match args.iter().position(|a| a == "--load") {
        Some(i) => fs::read(&args[i + 1]).unwrap(), // a segment `--save` wrote, of these rows and options
        None => build(base, d, &ids, &o).unwrap(),
    };
    let build_s = t.elapsed().as_secs_f64();
    if args.iter().any(|a| a == "--unchecked") {
        // The same bytes read without their read checks: under the magic of the same layout
        // without them (and saved so by `--save`).
        let unchecked: &[u8; 8] = match &bytes[..8] {
            b"PROVEN09" => b"PROVEN08",
            b"PROVEN07" => b"PROVEN06",
            _ => panic!("--unchecked: the segment keeps no read checks"),
        };
        bytes[..8].copy_from_slice(unchecked);
    }
    // The allocator's large blocks are 16-aligned; a second copy of a segment this size would not fit beside it.
    assert!(bytes.as_ptr() as usize % 8 == 0, "the segment's bytes are not 8-aligned");
    let seg = Segment::from_bytes(&bytes).unwrap();
    println!("built n={n} d={d} lists={} bytes_per_row={:.0} build_s={build_s:.1}", seg.lists(), bytes.len() as f64 / n as f64);
    if let Some(i) = args.iter().position(|a| a == "--save") {
        std::fs::write(&args[i + 1], &bytes).unwrap(); // for seglab (with --trailer 0)
    }
    if let Some(i) = args.iter().position(|a| a == "--fold") {
        let (mut best, mut len, mut magic) = (f64::INFINITY, 0, [0u8; 8]);
        for _ in 0..args[i + 1].parse::<usize>().unwrap() {
            let t = Instant::now();
            let fold = seg.fold(None, &[]);
            // (into words: a segment with read checks is written aligned to 8)
            let mut words = vec![0u64; fold.len().div_ceil(8)];
            // SAFETY: the words' bytes, as many as the fold writes, while the words live.
            let out = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), fold.len()) };
            fold.write(out).unwrap();
            best = best.min(t.elapsed().as_secs_f64());
            (len, magic) = (fold.len(), out[..8].try_into().unwrap());
        }
        println!("folded bytes_per_row={:.0} magic={} fold_s={best:.2}", len as f64 / n as f64, String::from_utf8_lossy(&magic));
    }

    let mut scratch = Scratch::default();
    {
        // What a query costs before it reads a row: a d x d rotation, here on stand-in numbers.
        let dot = |b: &[f32], a: &[f32]| -> f32 {
            let mut s = [0f32; 16];
            for (b, a) in b.chunks_exact(16).zip(a.chunks_exact(16)) {
                for i in 0..16 {
                    s[i] = b[i].mul_add(a[i], s[i]);
                }
            }
            s.iter().sum()
        };
        let (m, a) = (&base[..d * d], &queries[..d]);
        let c0 = counters();
        let mut sink = 0f32;
        for _ in 0..100 {
            sink += m.chunks_exact(d).map(|row| dot(row, std::hint::black_box(a))).sum::<f32>();
        }
        let c1 = counters();
        println!("rotation_kinstr={:.0} kcycles={:.0} ({sink:e})", (c1.0 - c0.0) as f64 / 1e5, (c1.1 - c0.1) as f64 / 1e5);
    }
    let tail: f64 = opt("--tail", "1.0").parse().unwrap();
    let hedge: f64 = opt("--hedge", "0.4").parse().unwrap();
    // (as pg_calipers's calipers.half_basis = auto: on above 1,024 dimensions)
    let half_basis = opt("--half-basis", if d > 1024 { "1" } else { "0" }) != "0";
    #[cfg(feature = "pages")]
    let mut page_file = args.iter().position(|a| a == "--pages").map(|i| std::io::BufWriter::new(File::create(&args[i + 1]).unwrap()));
    // (--rows FILE: per query and level, the rows whose codes the search read: probes, query, level, rows)
    #[cfg(feature = "pages")]
    let mut row_file = args.iter().position(|a| a == "--rows").map(|i| std::io::BufWriter::new(File::create(&args[i + 1]).unwrap()));
    let mut hit_file = args.iter().position(|a| a == "--hits").map(|i| std::io::BufWriter::new(File::create(&args[i + 1]).unwrap()));
    let passes: usize = opt("--passes", "1").parse().unwrap();
    for probes in opt("--probes", "0").split(',').map(|s| s.parse::<usize>().unwrap()) {
        let (mut ms, mut found, mut same, mut fetched, mut work) = (vec![f64::INFINITY; nq], 0, 0, 0, (0u64, 0u64));
        let mut reads = 0usize; // rows an ordered host fetches: those below the k-th distance, and the one that stops it
        let mut settled = 0usize;
        let mut cycles = vec![u64::MAX; nq];
        // (--perq FILE: a line a query: probes, query, best ms, fewest cycles, then what its search
        // did: rows swept, passed their sketch, outlasted the first level, finished, hits)
        let mut perq = vec![[0u64; 5]; nq];
        // (pages a query of the first pass read: all, and of row data)
        #[cfg(feature = "pages")]
        let mut page_counts: Vec<(usize, usize)> = Vec::with_capacity(nq);
        for pass in 0..=passes {
            scratch = Scratch::default();
            // the first pass warms the caches and is not counted; of the others each query keeps
            // its best time and fewest cycles (on a shared machine the best is the least disturbed)
            (found, same, fetched, work, reads) = (0, 0, 0, (0, 0), 0);
            settled = 0;
            for qi in 0..nq {
                let q = &queries[qi * d..][..d];
                let did = (scratch.swept, scratch.passed, scratch.outlasted, scratch.finished);
                let (t, before) = (Instant::now(), counters());
                let hits = seg.search_with(q, k, probes, Tolerance::default(), None, Tail { half_basis, hedge, ..Tail::from(tail) }, &mut scratch);
                let took = t.elapsed().as_secs_f64() * 1e3;
                let after = counters();
                if let (0, Some(f)) = (pass, hit_file.as_mut()) {
                    use std::io::Write;
                    writeln!(f, "{probes} {qi} {}", hits.iter().map(|h| format!("{}:{:016x}:{:016x}", h.id, h.lower.to_bits(), h.upper.to_bits())).collect::<Vec<_>>().join(" ")).unwrap();
                }
                #[cfg(feature = "pages")]
                {
                    // the segment's pages (8 KiB, or --page-bytes) this search read (with --pages, written out a line a query)
                    let (base_at, len) = (bytes.as_ptr() as usize, bytes.len());
                    let pb: usize = opt("--page-bytes", "8192").parse().unwrap();
                    let touched = calipers::touched();
                    let level_bytes = seg.level_bytes();
                    // (the levels in sections of their own; then, where rows lie in records, the records)
                    let sections = level_bytes.len() - seg.records().is_some() as usize;
                    if let (0, Some(f)) = (pass, row_file.as_mut()) {
                        // A line a query and level in a section of its own, "probes query level" then
                        // the rows the search read there.
                        use std::io::Write;
                        for (l, (codes, _)) in level_bytes[..sections].iter().enumerate() {
                            let (at, w) = (codes.as_ptr() as usize, codes.len() / n);
                            let mut rows: Vec<usize> = touched.iter().filter(|&&(a, _)| a >= at && a < at + codes.len()).map(|&(a, _)| (a - at) / w).collect();
                            rows.sort_unstable();
                            rows.dedup();
                            writeln!(f, "{probes} {qi} {l} {}", rows.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(" ")).unwrap();
                        }
                        if let Some(rec) = seg.records() {
                            // In records: a line a query, "probes query R record_bytes records_offset"
                            // then the offset in the records of each range the search read there (a
                            // row's place is offset / record_bytes, the level the offset within the
                            // record, counted from the first level in records: the levels in
                            // sections come before it).
                            let at = rec.as_ptr() as usize;
                            let mut offs: Vec<usize> = touched.iter().filter(|&&(a, _)| a >= at && a < at + rec.len()).map(|&(a, _)| a - at).collect();
                            offs.sort_unstable();
                            offs.dedup();
                            writeln!(f, "{probes} {qi} R {} {} {}", rec.len() / n, at - bytes.as_ptr() as usize, offs.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(" ")).unwrap();
                        }
                    }
                    let mut pages: Vec<usize> = touched.into_iter().filter(|&(a, _)| a >= base_at && a < base_at + len).flat_map(|(a, l)| (a - base_at) / pb..=(a - base_at + l.max(1) - 1) / pb).collect();
                    pages.sort_unstable();
                    pages.dedup();
                    if pass == 0 {
                        // (row data: the pages of the levels' codes and numbers, and of the records)
                        let ranges: Vec<(usize, usize)> = level_bytes.iter().flat_map(|&(c, m)| [c, m]).filter(|s| !s.is_empty()).map(|s| (s.as_ptr() as usize - base_at, s.as_ptr() as usize - base_at + s.len())).collect();
                        let of_rows = pages.iter().filter(|&&p| ranges.iter().any(|&(a, b)| p * pb < b && a < (p + 1) * pb)).count();
                        page_counts.push((pages.len(), of_rows));
                    }
                    if let (0, Some(f)) = (pass, page_file.as_mut()) {
                        use std::io::Write;
                        writeln!(f, "{probes} {qi} {}", pages.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(" ")).unwrap();
                    }
                }
                work = (work.0 + after.0 - before.0, work.1 + after.1 - before.1);
                if pass == 0 {
                    continue;
                }
                (ms[qi], cycles[qi]) = (ms[qi].min(took), cycles[qi].min(after.1 - before.1));
                perq[qi] = [scratch.swept - did.0, scratch.passed - did.1, scratch.outlasted - did.2, scratch.finished - did.3, hits.len() as u64];
                // the host's part: score what came back, keep the best k
                fetched += hits.len();
                // rows whose bounds overlap no other row's: a host that trusts the bounds need not score them
                let mut reach = f64::NEG_INFINITY;
                for (i, h) in hits.iter().enumerate() {
                    settled += (h.upper.is_finite() && h.lower > reach && hits.get(i + 1).is_none_or(|n| h.upper < n.lower)) as usize;
                    reach = reach.max(h.upper);
                }
                let mut scored: Vec<(f64, u64)> = hits.iter().map(|h| (sqdist(&base[h.id as usize * d..][..d], q), h.id)).collect();
                for (h, s) in hits.iter().zip(&scored) {
                    assert!(o.metric == Metric::Cosine || (h.lower <= s.0 && s.0 <= h.upper), "bounds {}..{} miss {}", h.lower, h.upper, s.0);
                }
                scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
                if let Some(&(kth, _)) = scored.get(k - 1) {
                    let below = hits.iter().filter(|h| h.lower < kth).count();
                    reads += (below + 1).min(hits.len());
                } else {
                    reads += hits.len();
                }
                scored.truncate(k);
                let want = &gt[qi * gt_k..][..k];
                found += scored.iter().filter(|s| want.contains(&(s.1 as i32))).count();
                same += scored.iter().map(|s| s.1 as i32).eq(want.iter().copied()) as usize;
            }
        }
        if let Some(i) = args.iter().position(|a| a == "--perq") {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&args[i + 1]).unwrap();
            for qi in 0..nq {
                let c = perq[qi];
                writeln!(f, "{probes} {qi} {:.4} {} {} {} {} {} {}", ms[qi], cycles[qi], c[0], c[1], c[2], c[3], c[4]).unwrap();
            }
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "k={k} probes={probes} tail={tail} hedge={hedge} recall={:.4} identical={same}/{nq} ms_median={:.3} ms_mean={:.3} ms_p95={:.3} host_fetches={:.1} host_reads={:.1} settled={:.1} kinstr={:.0} kcycles={:.0} swept={:.0} passed={:.0} outlasted={:.0} finished={:.1}",
            found as f64 / (nq * k) as f64,
            ms[nq / 2],
            ms.iter().sum::<f64>() / nq as f64,
            ms[nq * 95 / 100],
            fetched as f64 / nq as f64,
            reads as f64 / nq as f64,
            settled as f64 / nq as f64,
            work.0 as f64 / nq as f64 / 1e3,
            cycles.iter().sum::<u64>() as f64 / nq as f64 / 1e3,
            scratch.swept as f64 / nq as f64,
            scratch.passed as f64 / nq as f64,
            scratch.outlasted as f64 / nq as f64,
            scratch.finished as f64 / nq as f64
        );
        #[cfg(feature = "pages")]
        {
            let pb: usize = opt("--page-bytes", "8192").parse().unwrap();
            let (mut all, mut rows): (Vec<usize>, Vec<usize>) = page_counts.iter().copied().unzip();
            all.sort_unstable();
            rows.sort_unstable();
            let mean = |v: &[usize]| v.iter().sum::<usize>() as f64 / v.len() as f64;
            println!("pages probes={probes} page_bytes={pb} all_mean={:.1} all_p95={} rows_mean={:.1} rows_p95={}", mean(&all), all[nq * 95 / 100], mean(&rows), rows[nq * 95 / 100]);
        }
    }
}
