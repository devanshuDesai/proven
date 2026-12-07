//! leanbench <dir> --lists N --probes a,b --k 10 --nq 200 --reps 3: microseconds a query per probe count
use proven::{build, BuildOptions, Scratch, Segment, Tail, Tolerance};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |name: &str, default: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone()).unwrap_or(default.into());
    let dir = std::path::Path::new(&args[1]);
    let meta = std::fs::read_to_string(dir.join("meta.json")).unwrap();
    let d: usize = meta.split("\"d\": ").nth(1).unwrap().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap();
    let b = std::fs::read(dir.join("base.f32")).unwrap();
    let rows: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let n = rows.len() / d;
    let mut o = BuildOptions::default();
    o.lists = opt("--lists", "0").parse().unwrap();
    let ids: Vec<u64> = (0..n as u64).collect();
    let bytes = build(&rows, d, &ids, &o).unwrap();
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
    let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
    let k: usize = opt("--k", "10").parse().unwrap();
    let nq: usize = opt("--nq", "200").parse().unwrap();
    let reps: usize = opt("--reps", "3").parse().unwrap();
    let tail: f64 = opt("--tail", "0.5").parse().unwrap();
    let probes: Vec<usize> = opt("--probes", "8,64").split(',').map(|s| s.parse().unwrap()).collect();
    let mut s = Scratch::default();
    let qs: Vec<usize> = (0..nq).map(|i| (i * 7919 + 3) % n).collect();
    for &p in &probes {
        let mut best = f64::INFINITY; let mut hits = 0;
        for _ in 0..reps {
            s.swept = 0; s.outlasted = 0; s.finished = 0; s.passed = 0; hits = 0;
            let t = std::time::Instant::now();
            for &q in &qs { hits += seg.search_with(&rows[q * d..][..d], k, p, Tolerance::default(), None, Tail { share: tail, hedge: 0.4, half_basis: true }, &mut s).len(); }
            best = best.min(t.elapsed().as_secs_f64() * 1e6 / nq as f64);
        }
        println!("lists {} probes {p}: {best:.1} us/q  swept {} outlasted {} finished {} passed {} hits {}", seg.lists(), s.swept / nq as u64, s.outlasted / nq as u64, s.finished / nq as u64, s.passed / nq as u64, hits / nq);
    }
}
