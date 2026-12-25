//! stress2: stress with more build shapes (--copies, --levels, --cosine, --added share as Extra rows)
//! and, per list count, the neighbours found by the guess and by a proof of the same lists (tail 1),
//! as integer counts, plus a check that every hit's bounds hold its true distance.
//! Usage: stress2 <dir> [--k 1,10] [--tail 0.5] [--hedge 0.4] [--nq 200] [--keep 1.0] [--ladder ..]
//!        [--lists N] [--copies f] [--levels a,b] [--cosine] [--added f] [--perturb e] [--scale s] [--dump]
use calipers::{build, Added, BuildOptions, Extra, Scratch, Segment, Tail, Tolerance};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |name: &str, default: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone()).unwrap_or(default.into());
    let flag = |name: &str| args.iter().any(|a| a == name);
    let dir = std::path::Path::new(&args[1]);
    let meta = std::fs::read_to_string(dir.join("meta.json")).unwrap();
    let d: usize = meta.split("\"d\": ").nth(1).unwrap().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap();
    let b = std::fs::read(dir.join("base.f32")).unwrap();
    let rows: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let n = rows.len() / d;
    let ks: Vec<usize> = opt("--k", "10").split(',').map(|s| s.parse().unwrap()).collect();
    let tail: f64 = opt("--tail", "0.5").parse().unwrap();
    let hedge: f64 = opt("--hedge", "0.4").parse().unwrap();
    let nq: usize = opt("--nq", "200").parse().unwrap();
    let keep: f64 = opt("--keep", "1.0").parse().unwrap();
    let seed: u64 = opt("--seed", "1").parse().unwrap();
    let perturb: f64 = opt("--perturb", "-1").parse().unwrap();
    let added: f64 = opt("--added", "0").parse().unwrap();
    let cosine = flag("--cosine");
    let nb = ((1.0 - added) * n as f64).round() as usize; // rows built; the rest are added
    let ids: Vec<u64> = (0..nb as u64).collect();
    let mut o = BuildOptions::default();
    o.lists = opt("--lists", "0").parse().unwrap();
    o.copies = opt("--copies", "0").parse().unwrap();
    if cosine { o.metric = calipers::Metric::Cosine; }
    if let Some(i) = args.iter().position(|a| a == "--levels") { o.levels = args[i + 1].split(',').map(|s| s.parse().unwrap()).collect(); }
    if let Some(i) = args.iter().position(|a| a == "--sketch") { o.sketch = args[i + 1].parse().ok(); }
    let bytes = build(&rows[..nb * d], d, &ids, &o).unwrap();
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
    let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
    let enc: Vec<_> = (nb..n).map(|r| seg.encode(&rows[r * d..][..d]).unwrap()).collect();
    let extra = Extra::new(&seg, n - nb, |i| { let e = &enc[i]; Added { id: (nb + i) as u64, list: e.list, norm: e.norm, codes: &e.codes, numbers: &e.numbers, sketch: &e.sketch, sketch_numbers: e.sketch_numbers } });
    let unit = |v: &[f32]| -> Vec<f64> { let s = if cosine { v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt().max(f64::MIN_POSITIVE) } else { 1.0 }; v.iter().map(|&x| x as f64 / s).collect() };
    let dist = |a: &[f32], b: &[f32]| unit(a).iter().zip(unit(b)).map(|(&x, y)| (x - y).powi(2)).sum::<f64>();
    let hash = |r: u64| { let mut x = r.wrapping_add(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15)); x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9); x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb); x ^ (x >> 31) };
    let kept: Vec<bool> = (0..n as u64).map(|r| keep >= 1.0 || (hash(r) as f64 / u64::MAX as f64) < keep).collect();
    let mut bits = vec![0u64; nb.div_ceil(64).max(1)];
    let mut xbits = vec![0u64; (n - nb).div_ceil(64).max(1)];
    // (the segment's bits are by its own row order, `ids()`, not the order the rows were given in)
    for (p, &id) in seg.ids().iter().enumerate() { if kept[id as usize] { bits[p / 64] |= 1 << (p % 64) } }
    let _ = &mut xbits;
    // Extra keeps rows in list order: its bits are by position. Map them.
    let include = (keep < 1.0).then_some(&bits[..]);
    let lists = seg.lists();
    let mut ladder: Vec<usize> = match args.iter().position(|a| a == "--ladder") {
        Some(i) => args[i + 1].split(',').map(|s| s.parse().unwrap()).collect(),
        None => { let mut l: Vec<usize> = (0..16).map(|i| 1usize << i).take_while(|&p| p < lists).collect(); l.extend([lists / 2, lists * 3 / 4, lists - 1, lists, 0]); l }
    };
    ladder.dedup();
    let step = (n as u64).wrapping_mul(0x9e37) % n as u64 | 1;
    let queries: Vec<usize> = (0..nq).map(|i| ((i as u64 * step + seed) % n as u64) as usize).collect();
    println!("n {n} built {nb} d {d} lists {lists} tail {tail} hedge {hedge} keep {keep} nq {nq} copies {} levels {:?}", o.copies, o.levels);
    let mean: Vec<f64> = (0..d).map(|j| (0..n).map(|r| rows[r * d + j] as f64).sum::<f64>() / n as f64).collect();
    let sd = ((0..n * d).map(|i| (rows[i] as f64 - mean[i % d]).powi(2)).sum::<f64>() / (n * d) as f64).sqrt();
    let mut g = seed.wrapping_add(12345);
    let mut gauss = move || { let mut u = || { g ^= g << 13; g ^= g >> 7; g ^= g << 17; (g >> 11) as f64 / (1u64 << 53) as f64 }; let (a, b) = (u().max(1e-300), u()); (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos() };
    let scale: f64 = opt("--scale", "1").parse().unwrap();
    let qv: Vec<Vec<f32>> = queries.iter().map(|&q| rows[q * d..][..d].iter().enumerate().map(|(j, &x)| { let x = mean[j] + scale * (x as f64 - mean[j]); if perturb >= 0.0 { (x + perturb * sd * gauss()) as f32 } else { x as f32 } }).collect()).collect();
    let me = |q: usize| if perturb >= 0.0 { u64::MAX } else { q as u64 };
    let mut s = Scratch::default();
    let mut bad = 0usize;
    for &k in &ks {
        let truths: Vec<Vec<f64>> = queries.iter().enumerate().map(|(qi, &q)| {
            let mut t: Vec<f64> = (0..n).filter(|&r| r as u64 != me(q) && kept[r]).map(|r| dist(&rows[r * d..][..d], &qv[qi])).collect();
            let kk = k.min(t.len()); if kk == 0 { return Vec::new(); }
            t.select_nth_unstable_by(kk - 1, |a, b| a.partial_cmp(b).unwrap()); t.truncate(kk); t.sort_by(|a, b| a.partial_cmp(b).unwrap()); t
        }).collect();
        let mut out = Vec::new();
        for &pr in &ladder {
            let (mut found, mut fproof, mut asked, mut got, mut below) = (0usize, 0usize, 0usize, 0usize, 0usize);
            s.passed = 0;
            for (qi, &q) in queries.iter().enumerate() {
                let query = &qv[qi][..];
                let kk = if perturb >= 0.0 { k } else { k + 1 };
                let mut count = |share: f64, hedge: f64, s: &mut Scratch| -> (usize, usize) {
                    let t = Tail { share, hedge, half_basis: true, short_basis: false };
                    let hits = if nb < n { seg.search_also(query, kk, pr, Tolerance::default(), include, t, &[(&extra, None)], s) } else { seg.search_with(query, kk, pr, Tolerance::default(), include, t, s) };
                    for h in &hits {
                        let td = dist(&rows[h.id as usize * d..][..d], query);
                        if !(h.lower <= td * (1.0 + 1e-6) + 1e-9 && (td <= h.upper * (1.0 + 1e-6) + 1e-9)) { bad += 1; if bad < 10 { eprintln!("BOUNDS q{q} p{pr} id {} {}..{} true {td}", h.id, h.lower, h.upper); } }
                    }
                    let mut scored: Vec<f64> = hits.iter().filter(|h| h.id != me(q) && kept[h.id as usize]).map(|h| dist(&rows[h.id as usize * d..][..d], query)).collect();
                    scored.sort_by(|a, b| a.partial_cmp(b).unwrap()); scored.truncate(k);
                    let kth = truths[qi].last().copied().unwrap_or(f64::INFINITY);
                    (scored.iter().filter(|&&a| a <= kth * (1.0 + 1e-9) + 1e-12).count().min(truths[qi].len()), hits.len())
                };
                let (f, h) = count(tail, hedge, &mut s);
                let (fp, _) = if flag("--noproof") { (0, 0) } else { count(1.0, 1.0, &mut s) };
                if fp > f { below += 1; }
                if flag("--dump") { println!("dump k{k} p{pr} q{q} found {f} proof {fp} hits {h}"); }
                found += f; fproof += fp; asked += truths[qi].len(); got += h;
            }
            out.push(format!("{pr}:{found}/{fproof}/{asked}/b{below}/h{:.0}", got as f64 / nq as f64));
        }
        println!("k{k:>5}: {}", out.join(" "));
    }
    println!("bounds violations {bad}");
}
