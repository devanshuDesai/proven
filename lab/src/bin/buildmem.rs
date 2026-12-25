//! The memory a segment build holds: the vectors are a read-only map of the dataset's file (as the
//! Postgres build maps its temporary file), and this process's footprint (anonymous and
//! compressed pages, swapped ones included; a file's clean pages in the page cache are not in it)
//! is read every 50 ms while the build runs. With `--file` the segment goes into a map of a new
//! file, as `pg_calipers` writes it; without, into memory, as `build` returns it.
//!
//! Usage: buildmem <dataset dir> [--file <path>] [--cosine]

use memmap2::{Mmap, MmapMut};
use calipers::{BuildOptions, Metric};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::{env, fs, fs::File, path::Path, time::Instant};

#[cfg(target_os = "macos")]
fn footprint() -> u64 {
    unsafe extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
    }
    let mut info = [0u64; 64]; // rusage_info_v2: phys_footprint is its tenth word
    // SAFETY: the buffer is larger than any rusage_info flavor.
    unsafe { proc_pid_rusage(std::process::id() as i32, 2, info.as_mut_ptr()) };
    info[9]
}

/// On Linux, the process's anonymous resident memory (RssAnon), the nearest to macOS's footprint
/// (swapped pages are not in it).
#[cfg(not(target_os = "macos"))]
fn footprint() -> u64 {
    let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
    status.lines().find_map(|l| l.strip_prefix("RssAnon:")).and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok()).unwrap_or(0) * 1024
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let dir = Path::new(&args[1]);
    let meta = fs::read_to_string(dir.join("meta.json")).unwrap();
    let num = |key: &str| -> usize { meta.split(&format!("\"{key}\": ")).nth(1).unwrap().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap() };
    let (n, d) = (num("n"), num("d"));
    // SAFETY: a read-only map of a file nothing rewrites while this runs.
    let map = unsafe { Mmap::map(&File::open(dir.join("base.f32")).unwrap()).unwrap() };
    // SAFETY: page-aligned bytes of f32s.
    let base = unsafe { std::slice::from_raw_parts(map.as_ptr().cast::<f32>(), n * d) };
    let touched: f64 = base.iter().step_by(1024).map(|&x| x as f64).sum(); // every page read once
    let before = footprint();
    let (peak, done) = (AtomicU64::new(before), AtomicBool::new(false));
    let mut o = BuildOptions::default();
    o.metric = if args.iter().any(|a| a == "--cosine") { Metric::Cosine } else { Metric::L2 };
    let ids: Vec<u64> = (0..n as u64).collect();
    let file = args.iter().position(|a| a == "--file").map(|i| args[i + 1].clone());
    let t = Instant::now();
    let len = std::thread::scope(|s| {
        s.spawn(|| while !done.load(Relaxed) {
            peak.fetch_max(footprint(), Relaxed);
            std::thread::sleep(std::time::Duration::from_millis(50));
        });
        let len = match &file {
            Some(path) => calipers::build_to(base, d, &ids, &o, |len| {
                let f = fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(path)?;
                f.set_len(len as u64)?;
                // SAFETY: our own new file.
                unsafe { MmapMut::map_mut(&f) }
            }).unwrap().len(),
            None => calipers::build(base, d, &ids, &o).unwrap().len(),
        };
        done.store(true, Relaxed);
        len
    });
    if let Some(path) = &file {
        let _ = fs::remove_file(path);
    }
    let mb = |b: u64| b >> 20;
    println!("buildmem n={n} d={d} into={} segment_mb={} build_s={:.1} footprint_before_mb={} footprint_peak_mb={} peak_less_before_bytes_per_row={:.0} ({touched:.0})", if file.is_some() { "file" } else { "memory" }, len >> 20, t.elapsed().as_secs_f64(), mb(before), mb(peak.load(Relaxed)), (peak.load(Relaxed) - before) as f64 / n as f64);
}
