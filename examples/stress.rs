//! Stress recall: recall (by distance, so ties are not misses) and rows read past the sketches per
//! list count, on the calipers_hedge rows (a row count) or a dataset dir (base.f32 + meta.json).
//! Queries are rows of the data (themselves left out), as xhedge did.
//! Each list count prints recall/rows passed past their sketches/rows handed back, per query
//! (with --more also rows swept, outlasting the first level and finished; with --dump a line a
//! query). The synthetic sets of the recall tables (4 dimensions, one dominant direction, rank 6
//! in 768, 40 tight clusters) are written by numpy as base.f32 + meta.json ({"n", "d"}).
//! Usage: stress <n|dir> [--k 10,100,1000] [--tail 0.5] [--hedge 0.4] [--nq 200] [--keep 1.0]
//!        [--ladder 1,2,4,..] [--lists N] [--sketch N] [--seed 1] [--more] [--dump]
use calipers::{build, BuildOptions, Scratch, Segment, Tail, Tolerance};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |name: &str, default: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone()).unwrap_or(default.into());
    let (rows, d): (Vec<f32>, usize) = if let Ok(n) = args[1].parse::<usize>() {
        let d = 16usize;
        ((1..=n).flat_map(|i| (1..=d).map(move |j| ((i as f64 * 0.53 + j as f64 * 0.9).sin() + (i % 13) as f64 * 0.25 * (j as f64 * 1.3).cos()) as f32)).collect(), d)
    } else {
        let dir = std::path::Path::new(&args[1]);
        let meta = std::fs::read_to_string(dir.join("meta.json")).unwrap();
        let d: usize = meta.split("\"d\": ").nth(1).unwrap().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap();
        let b = std::fs::read(dir.join("base.f32")).unwrap();
        (b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(), d)
    };
    let n = rows.len() / d;
    let ks: Vec<usize> = opt("--k", "10").split(',').map(|s| s.parse().unwrap()).collect();
    let tail: f64 = opt("--tail", "0.5").parse().unwrap();
    let hedge: f64 = opt("--hedge", "0.4").parse().unwrap();
    let nq: usize = opt("--nq", "200").parse().unwrap();
    let keep: f64 = opt("--keep", "1.0").parse().unwrap();
    let seed: u64 = opt("--seed", "1").parse().unwrap();
    // with --perturb e, a query is a row moved by e times the rows' spread per coordinate, the
    // search asks for k (not k + 1) and the row itself counts
    let perturb: f64 = opt("--perturb", "-1").parse().unwrap();
    let ids: Vec<u64> = (0..n as u64).collect();
    let mut o = BuildOptions::default();
    o.lists = opt("--lists", "0").parse().unwrap();
    if let Some(i) = args.iter().position(|a| a == "--sketch") {
        o.sketch = args[i + 1].parse().ok();
    }
    let bytes = build(&rows, d, &ids, &o).unwrap();
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
    let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
    let dist = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum::<f64>();
    // a filter keeping about `keep` of the rows, by a hash of the row
    let hash = |r: u64| {
        let mut x = r.wrapping_add(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    };
    let kept: Vec<bool> = (0..n as u64).map(|r| keep >= 1.0 || (hash(r) as f64 / u64::MAX as f64) < keep).collect();
    let mut bits = vec![0u64; n.div_ceil(64)];
    // (a bit per row in the segment's own order, `ids()`: the build files rows by list)
    for (p, &id) in seg.ids().iter().enumerate() {
        if kept[id as usize] {
            bits[p / 64] |= 1 << (p % 64);
        }
    }
    let include = (keep < 1.0).then_some(&bits[..]);
    let lists = seg.lists();
    let mut ladder: Vec<usize> = match args.iter().position(|a| a == "--ladder") {
        Some(i) => args[i + 1].split(',').map(|s| s.parse().unwrap()).collect(),
        None => {
            let mut l: Vec<usize> = (0..16).map(|i| 1usize << i).take_while(|&p| p < lists).collect();
            l.extend([lists / 2, lists * 3 / 4, lists - 1, lists, 0]);
            l
        }
    };
    ladder.dedup();
    let step = (n as u64).wrapping_mul(0x9e37) % n as u64 | 1; // queries spread over the rows
    let queries: Vec<usize> = (0..nq).map(|i| ((i as u64 * step + seed) % n as u64) as usize).collect();
    let sizes: Vec<usize> = {
        // list sizes, for the record: the build's lists are opaque here, so only their count
        vec![lists]
    };
    println!("n {n} d {d} lists {lists} tail {tail} hedge {hedge} keep {keep} nq {nq} {sizes:?}");
    let mean: Vec<f64> = (0..d).map(|j| (0..n).map(|r| rows[r * d + j] as f64).sum::<f64>() / n as f64).collect();
    let sd = ((0..n * d).map(|i| (rows[i] as f64 - mean[i % d]).powi(2)).sum::<f64>() / (n * d) as f64).sqrt();
    let mut g = seed.wrapping_add(12345);
    let mut gauss = move || {
        let mut u = || { g ^= g << 13; g ^= g >> 7; g ^= g << 17; (g >> 11) as f64 / (1u64 << 53) as f64 };
        let (a, b) = (u().max(1e-300), u());
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    };
    // with --scale s, a query is moved away from the mean, s times as far (s > 1: queries whose neighbours are all far)
    let scale: f64 = opt("--scale", "1").parse().unwrap();
    let qv: Vec<Vec<f32>> = queries.iter().map(|&q| rows[q * d..][..d].iter().enumerate().map(|(j, &x)| {
        let x = mean[j] + scale * (x as f64 - mean[j]);
        if perturb >= 0.0 { (x + perturb * sd * gauss()) as f32 } else { x as f32 }
    }).collect()).collect();
    let me = |q: usize| if perturb >= 0.0 { u64::MAX } else { q as u64 };
    let mut s = Scratch::default();
    for &k in &ks {
        // the truth by brute force: the k nearest included rows other than the query itself
        let truths: Vec<Vec<f64>> = queries.iter().map(|&q| {
            let query = &qv[queries.iter().position(|&x| x == q).unwrap()][..];
            let mut t: Vec<f64> = (0..n).filter(|&r| r as u64 != me(q) && kept[r]).map(|r| dist(&rows[r * d..][..d], query)).collect();
            let kk = k.min(t.len());
            if kk == 0 { return Vec::new(); }
            t.select_nth_unstable_by(kk - 1, |a, b| a.partial_cmp(b).unwrap());
            t.truncate(kk);
            t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            t
        }).collect();
        let mut out = Vec::new();
        for &pr in &ladder {
            let (mut found, mut asked, mut got, mut worst) = (0usize, 0usize, 0usize, 1.0f64);
            s.passed = 0;
            s.swept = 0;
            s.outlasted = 0;
            s.finished = 0;
            for (qi, &q) in queries.iter().enumerate() {
                let query = &qv[qi][..];
                let t = Tail { share: tail, hedge, half_basis: true, short_basis: false };
                let hits = seg.search_with(query, if perturb >= 0.0 { k } else { k + 1 }, pr, Tolerance::default(), include, t, &mut s);
                let mut scored: Vec<f64> = hits.iter().filter(|h| h.id != me(q)).map(|h| dist(&rows[h.id as usize * d..][..d], query)).collect();
                scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
                scored.truncate(k);
                let tr = &truths[qi];
                let kth = tr.last().copied().unwrap_or(f64::INFINITY);
                let f = scored.iter().filter(|&&a| a <= kth * (1.0 + 1e-9) + 1e-12).count().min(tr.len());
                if args.iter().any(|a| a == "--dump") {
                    println!("dump k{k} p{pr} q{q} found {f} hits {}", hits.len());
                }
                found += f;
                asked += tr.len();
                got += hits.len();
                if !tr.is_empty() {
                    worst = worst.min(f as f64 / tr.len() as f64);
                }
            }
            if args.iter().any(|a| a == "--more") {
                out.push(format!("{pr}:{:.4}/sw{:.0}/pa{:.0}/ou{:.0}/fi{:.0}/{:.0}", found as f64 / asked.max(1) as f64, s.swept as f64 / nq as f64, s.passed as f64 / nq as f64, s.outlasted as f64 / nq as f64, s.finished as f64 / nq as f64, got as f64 / nq as f64));
            } else {
                out.push(format!("{pr}:{:.4}/{:.0}/{:.0}", found as f64 / asked.max(1) as f64, s.passed as f64 / nq as f64, got as f64 / nq as f64));
            }
            let _ = worst;
        }
        println!("k{k:>5}: {}", out.join(" "));
    }
}
