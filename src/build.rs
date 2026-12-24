//! Building a segment: centre, rotate to the PCA basis, partition, encode.
//!
//! Everything the bounds rely on is computed in f64 against the basis as it is stored (f32): the
//! rotated coordinates, what each code got wrong, the norms of the uncovered coordinates, and how
//! far the stored basis is from orthonormal.

use crate::{pack4, CheckKind, Metric, FIXED, MAGIC, MAGIC_04, MAGIC_06, MAGIC_07, MAGIC_08, MAGIC_09, MAGIC_10, MAX_LEVELS};
#[cfg(miri)]
use crate::miri::{matmul, prelude::*};
#[cfg(not(miri))]
use faer::linalg::matmul::matmul;
#[cfg(not(miri))]
use faer::Side;
use faer::{Accum, Mat, MatMut, MatRef, Par};
#[cfg(not(miri))]
use rayon::prelude::*;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// How to build a segment. `Default` suits most collections.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct BuildOptions {
    pub metric: Metric,
    /// Lists to partition the rows into; 0 picks one for about every 64 rows (short lists and many
    /// of them: a search then reads few rows it does not need, and ranking the lists is cheap
    /// because their centres are int8 too).
    pub lists: usize,
    /// Rotated coordinates per level, each a multiple of 16 and summing to the dimension rounded up
    /// to 16; empty picks a sixth of them, the same again, then doubling (128, 128, 256, 256 for 768).
    pub levels: Vec<usize>,
    /// The int8 range covers this many standard deviations of each rotated coordinate.
    pub clip: f32,
    /// Bits of each level's codes, 8 or 4, one per level of `levels` (as given, or as they are
    /// picked); empty keeps every level at 8. The first level is always 8: every row's is read.
    /// A 4-bit level keeps two coordinates a byte, on a step `CLIP4` standard deviations over 7:
    /// half the bytes, and a code that is off by more, which its stored error norm still bounds
    /// (so wider bounds, not wrong ones). Its width must be a multiple of 32.
    pub bits: Vec<usize>,
    /// When `bits` is empty: make the last two levels (as given, or as picked and cut by `rest`)
    /// one block, and split it into a level of int8 codes and one of 4-bit codes of half its width
    /// (rounded down to 32). On Cohere's 768 dimensions that is levels of 128, 192 and 192 at 8, 8
    /// and 4 bits: 512 bytes a row against 608, with the same recall (see the README). Fewer than
    /// three levels, or a block under 64 coordinates, keep every level at 8. Off by default.
    pub four_bit_tail: bool,
    /// The share of rows also stored under a second list: the rows that lie where a search coming
    /// for them is most likely to read the wrong list first. A search of some lists reads the
    /// copies too; a search of every list never does. 0, the default, stores none: on 100k rows
    /// the recall the copies add costs as many instructions as reading more lists would.
    pub copies: f32,
    /// Leading rotated coordinates each row keeps a sign bit for, beside four small numbers: its
    /// sketch, which a search that is allowed to guess reads first and which settles most rows.
    /// `None` takes as few (in 64s) as leave at most SKETCH_REST of the rows' variance past them:
    /// 192 on Cohere's 768-dimension embeddings (32 bytes a row against the first level's 144),
    /// 384 on OpenAI's 1,536. A number is rounded down to 16 and kept between the centres'
    /// coordinates and the dimension; `Some(0)` keeps no sketches.
    pub sketch: Option<usize>,
    /// The share of the rows' variance that may be left without codes. The trailing rotated
    /// coordinates that together hold less than this are kept as one norm a row: no codes for
    /// them, no rows of the basis, and a query is not rotated into them. Their part of an inner
    /// product is then bounded by the two norms instead of read, which widens a row's bounds by
    /// about this share of the variance. At the default, 768-dimension Cohere embeddings keep
    /// codes for 512 coordinates (the last 256 hold 0.5% of the variance): a third less to store
    /// and a third less rotation. 0 codes every coordinate. Ignored when `levels` is given: they
    /// then say how many coordinates are coded (fewer than the dimension is allowed).
    pub rest: f32,
    /// Store each list's rows near each other in space near each other in the segment
    /// (`order_lists`), not in the order they were given. A search reads, of each list it
    /// sweeps, the levels of the rows near the query only, so these then share pages: fewer of
    /// them to read when the segment is not all in memory, and fewer cache lines when it is. It
    /// changes no answer. On by default.
    pub order: bool,
    /// A flag the host sets to stop the build: it is read between blocks of rows and between the
    /// partition's steps (several times a second on embeddings of 768 dimensions), and once it is
    /// set the build returns an error of kind `Interrupted`, whether it has called `make` or not.
    /// The eigendecomposition of the covariance is the one step not divided.
    pub cancel: Option<Arc<AtomicBool>>,
    /// Where rows have sketches, keep each row's levels together in a record, rather than a section
    /// a level, and its first level a second time in sections of their own, the rows side by side
    /// (`MAGIC_08`). A search reads the levels of a row read past its sketch together, from its
    /// record, so such a row costs one page, not one a level, when the segment is not all in
    /// memory; a search that reads the first level of whole lists (an exact one, one that proves)
    /// reads it from its own sections, as densely as in sections. The arithmetic and the answers
    /// are the same; the first level is kept twice (Cohere 1M: 777 bytes a row, 633 with it in
    /// the records only, 608 in sections). On by default; a fold, and a segment made again from its
    /// model, always keep this layout where there are sketches.
    ///
    /// Builds before it kept the first level in the records only (`MAGIC_06`); such segments are
    /// read as before, and folded into this layout. Against them, on Cohere 1M in memory (15,627
    /// lists, read checks on both, the segments searched in turn in one process): an exact search
    /// takes 0.42 of the time, a search of 256 or 1,024 lists that proves 0.86 and 0.70, one of
    /// 64 to 4,096 lists at a share of 0.5 0.98 to 1.01 (the median round of 16). Not all in
    /// memory (1,000 lists, 256-bit sketches, 40 to 320 lists), a search at a share of 0.5 reads
    /// as many 4 KiB pages of row data as theirs, and one at a share of 1 0.53 to 0.86 times them.
    pub records: bool,
    /// The most bytes of the segment one pass of the encoding writes into (0: no limit). The
    /// encoding writes each row at its place, in list order, so one pass over the rows in the
    /// order given writes all over the segment; where `make` gives a file mapped into memory and
    /// the system cannot keep all of it in memory, its pages are then written out and read back
    /// many times (Cohere 1M in 512 MiB: 9 GB written for a 608 MB segment). With a window, the
    /// encoding passes over the rows as many times as windows are needed, each pass encoding the
    /// rows whose places fall in its window: each page is then written in one pass, and the rows
    /// are read as many times. The bytes are the same.
    pub window: usize,
    /// Where rows lie in records (`records`), keep a checksum of every unit of bytes a search reads
    /// (`MAGIC_09`, see `check`; CRC-32Cs, or sums: `check_sums`): each search then checks what it
    /// reads and reports bytes that changed since the build (`Scratch::damage`) instead of
    /// answering from them. On by default. Folds of the segment and the reencoder of its model
    /// keep its kind (`CheckKind`).
    pub checks: bool,
    /// With `checks`: the rows, sketch blocks and centres get sums instead of CRCs (`check`), which
    /// the kernels add up as they read them, for all the rows a search reads of a level at once.
    /// They catch every error of one or two bits, and rows swapped (but for rows whose sums agree,
    /// as rows that differ only in words of equal lanes do), in what a search reads at once;
    /// errors of three or four bits and random bytes only all but surely (a 32-bit word replaced
    /// by random bits keeps its sum about one time in 2^21.5), where a CRC catches every
    /// error of up to three bits in a unit and misses random bytes one time in 2^32. They take 8
    /// bytes a row and level to a CRC's 4 (Cohere 1M: 633 MB, 620 MB with CRCs, 608 MB without
    /// checks). On by default. On Cohere 1M, against no checks (one binary, runs alternated
    /// ABCCBA three times), CRCs made searches of 64 to 256 lists 29% to 64% slower and exact ones
    /// 116%; sums 6% to 18%, and 16%. Alternated batch by batch in one process, which is steadier:
    /// sums 11% to 14%, and 13% to 15%.
    pub check_sums: bool,
    /// With `checks` (and rows in records), also store the basis as int16 codes with a scale a row
    /// and a proved bound on what they change (`scan::ShortBasis`), in a section of its own
    /// (`MAGIC_10`, which readers of `MAGIC_09` refuse): a search whose host has locked those
    /// pages in memory and had them checked (`Segment::trust_short_basis`) may then rotate with it
    /// (`Tail::short_basis`), reading half the bytes of the f32 basis. Every process that maps the
    /// segment reads the same copy. Making it costs about 25 ms at 768 dimensions; past a bound
    /// on that work (`scan::SHORT_WORK`), or where no bound is proved, none is stored. Off by
    /// default. Folds of the segment and the reencoder of its model keep it.
    pub short_basis: bool,
}

impl BuildOptions {
    /// The read checks these options ask for (where rows lie in records).
    pub fn check_kind(&self) -> CheckKind {
        match (self.checks, self.check_sums) {
            (false, _) => CheckKind::None,
            (true, false) => CheckKind::Crc,
            (true, true) => CheckKind::Sums,
        }
    }
}

impl Default for BuildOptions {
    fn default() -> Self {
        BuildOptions { metric: Metric::L2, lists: 0, levels: Vec::new(), clip: 4.0, bits: Vec::new(), four_bit_tail: false, copies: 0.0, sketch: None, rest: 0.006, order: true, cancel: None, records: true, window: 0, checks: true, check_sums: true, short_basis: false }
    }
}

/// faer on every thread of the rayon pool it runs in (under Miri, no pool is started).
#[inline(always)]
fn threads() -> Par {
    if cfg!(miri) { Par::Seq } else { Par::rayon(0) }
}

/// Has the host asked the build to stop?
fn stopped(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|c| c.load(Ordering::Relaxed))
}

/// The error a build returns once it has been asked to stop.
fn check(cancel: Option<&AtomicBool>) -> io::Result<()> {
    if stopped(cancel) { Err(io::Error::new(io::ErrorKind::Interrupted, "the build was cancelled")) } else { Ok(()) }
}

pub(crate) const BLOCK: usize = 4096; // rows rotated at a time
const KM_DIMS: usize = 128; // leading rotated coordinates the partition is trained on
const KM_ITERS: usize = 10;
const ROWS_PER_LIST: usize = 64;
const FLAT_LISTS: usize = 1024; // up to here k-means compares every row with every centre
const NEAR_GROUPS: usize = 24; // past it, a row is compared with the centres of this many groups
const ROUNDS: usize = 6; // of Lloyd's steps over all the lists after the groups are split
const SECOND_LISTS: usize = 16; // lists, nearest a row's own, that its second copy may go to
/// `order_lists` splits a list's rows until a part has at most this many (a 4 KiB page holds 32
/// rows of a 128-coordinate level).
const ORDER_LEAF: usize = 16;
/// Steps of power iteration for the direction each split is made along.
const ORDER_STEPS: usize = 3;
const ALONG: f32 = 4.0; // how much more a second list's residual counts along the first's (SOAR's lambda)
/// The share of the rows' variance a sketch may leave past its coordinates. What lies past them
/// is what a sketch cannot see, and its allowance grows with it: on OpenAI's embeddings a third of
/// the variance is past coordinate 192, and with 192 bits 14% of the rows a 512-list search read
/// passed their sketch (0.9932 in 0.407 ms, kernel); with 384 bits, 15% past them, 1.8% passed
/// (0.9930 in 0.311 ms), and 512 bits lost recall (0.9914). Cohere's have 16.5% past 192.
const SKETCH_REST: f64 = 0.18;
/// The standard deviations of a coordinate that a 4-bit code's range (-7..=7) covers.
pub(crate) const CLIP4: f32 = 2.6;

fn invalid(what: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what)
}

/// The first-level widths the scan has a kernel for, in 16-coordinate pieces.
pub(crate) const FIRST_PIECES: [usize; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24];

/// A first level of about a sixth of the coordinates (128 of 768, 256 of 1536: what measured best
/// on embeddings of those sizes), a second as wide, then doubling.
fn default_levels(dp: usize) -> Vec<usize> {
    let first = FIRST_PIECES.iter().map(|p| p * 16).filter(|&w| w <= (dp / 6).max(16)).max().unwrap();
    let mut levels = vec![first];
    let mut covered = first;
    while covered < dp {
        let w = if levels.len() == MAX_LEVELS - 1 { dp - covered } else { (dp - covered).min(covered) };
        levels.push(w);
        covered += w;
    }
    levels
}

/// `BuildOptions::four_bit_tail`: the last two of `levels` made one block of an int8 level and a
/// 4-bit level of half the block (rounded down to 32), or `levels` all int8 when there are fewer
/// than three or the block is under 64 coordinates. Widths stay multiples of 16, and the 4-bit
/// level's a multiple of 32.
pub(crate) fn four_bit_tail(levels: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let m = levels.len();
    let block = if m >= 3 { levels[m - 2] + levels[m - 1] } else { 0 };
    let four = block / 2 / 32 * 32;
    if four == 0 {
        return (levels.to_vec(), vec![8; m]);
    }
    let mut out = levels[..m - 2].to_vec();
    out.extend([block - four, four]);
    let mut bits = vec![8; m];
    bits[m - 1] = 4;
    (out, bits)
}

/// The rows a build reads, one at a time: a slice of floats (`build`), or the host's own storage
/// (16-bit floats in a file, say, or rows extended by a coordinate as they are read), so it need
/// not hold every row as f32 at once. A build reads each row several times, from several threads
/// (one at a time each), and must be given the same floats each time.
pub trait Rows: Sync {
    /// The number of rows.
    fn len(&self) -> usize;
    /// Whether there are none.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The floats in a row.
    fn dim(&self) -> usize;
    /// Row `r` (below `len()`) into `out`, which holds `dim()` floats.
    fn row(&self, r: usize, out: &mut [f32]);
}

/// Rows of `d` floats, row-major, in a slice.
struct Slice<'a> {
    vectors: &'a [f32],
    d: usize,
}

impl Rows for Slice<'_> {
    fn len(&self) -> usize {
        self.vectors.len() / self.d
    }
    fn dim(&self) -> usize {
        self.d
    }
    fn row(&self, r: usize, out: &mut [f32]) {
        out.copy_from_slice(&self.vectors[r * self.d..][..self.d]);
    }
}

/// `rows` of `x` as f64, scaled to unit length for cosine, minus `mean` if given; an error if one
/// is not finite. `v` holds a row as it is read.
pub(crate) fn block(x: &(impl Rows + ?Sized), rows: impl IntoIterator<Item = usize>, metric: Metric, mean: Option<&[f32]>, v: &mut [f32], out: &mut Vec<f64>) -> io::Result<()> {
    let rows: Vec<usize> = rows.into_iter().collect();
    let d = v.len();
    // (every float is written below: a buffer used before is not zeroed again)
    out.truncate(rows.len() * d);
    out.resize(rows.len() * d, 0.0);
    // Rows are made one by one, each by the same sums in the same order, so a row's floats do not
    // depend on the threads; but its sum of squares is a chain of additions the compiler may not
    // reorder, so many rows take a thread each.
    if rows.len() < 64 {
        return out.chunks_exact_mut(d).zip(&rows).try_for_each(|(o, &r)| block_row(x, r, metric, mean, v, o));
    }
    out.par_chunks_exact_mut(d).zip(rows.par_iter()).try_for_each_init(|| vec![0f32; d], |v, (o, &r)| block_row(x, r, metric, mean, v, o))
}

/// Row `r` of `x`, as `block` makes it, into `out`.
fn block_row(x: &(impl Rows + ?Sized), r: usize, metric: Metric, mean: Option<&[f32]>, v: &mut [f32], out: &mut [f64]) -> io::Result<()> {
    x.row(r, v);
    if v.iter().any(|v| !v.is_finite()) {
        return Err(invalid("vectors must be finite".into()));
    }
    let v = &*v;
    let scale = match metric {
        Metric::L2 => 1.0,
        Metric::Cosine => 1.0 / v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt().max(f64::MIN_POSITIVE),
    };
    match mean {
        Some(m) => out.iter_mut().zip(v.iter().zip(m)).for_each(|(o, (&x, &m))| *o = x as f64 * scale - m as f64),
        None => out.iter_mut().zip(v).for_each(|(o, &x)| *o = x as f64 * scale),
    }
    Ok(())
}

/// `x` (rows x d, row-major) times the transpose of `b` (k x d, row-major), into `out` (rows x k).
/// A row's results do not depend on the rows beside it: faer sums one row (a product of a matrix
/// and a vector) in another order than it sums each row of several, so one row is multiplied as
/// two, itself twice, and the first result kept. (A row is then encoded the same in any block: a
/// build in windows, a cache made again from the table, a last block of one row.)
macro_rules! times_transposed {
    ($name:ident, $t:ty) => {
        pub(crate) fn $name(x: &[$t], b: &[$t], d: usize, out: &mut [$t]) {
            let (rows, k) = (x.len() / d, b.len() / d);
            if rows == 1 {
                let (two, mut both) = ([x, x].concat(), vec![0 as $t; 2 * k]);
                $name(&two, b, d, &mut both);
                out[..k].copy_from_slice(&both[..k]);
                return;
            }
            matmul(MatMut::from_row_major_slice_mut(out, rows, k), Accum::Replace, MatRef::from_row_major_slice(x, rows, d), MatRef::from_row_major_slice(b, k, d).transpose(), 1.0, threads());
        }
    };
}
times_transposed!(times_transposed_f32, f32);
times_transposed!(times_transposed_f64, f64);

/// The list of each row of `x` (rows x cd): the centroid with the smallest squared distance.
fn assign(x: &[f32], cent: &[f32], cd: usize, out: &mut [u32]) {
    let lists = cent.len() / cd;
    let norms: Vec<f32> = cent.chunks_exact(cd).map(|c| c.iter().map(|v| v * v).sum()).collect();
    // (rows at a time such that their scores stay near a million floats: several of these run at once)
    let at_once = ((1 << 20) / lists.max(1)).clamp(16, BLOCK);
    let mut scores = vec![0f32; at_once * lists];
    for (xb, ob) in x.chunks(at_once * cd).zip(out.chunks_mut(at_once)) {
        let s = &mut scores[..ob.len() * lists];
        times_transposed_f32(xb, cent, cd, s);
        ob.par_iter_mut().zip(s.par_chunks_exact(lists)).for_each(|(o, row)| *o = nearest(row, &norms));
    }
}

/// The first `i` with the smallest `norms[i] - 2 dots[i]` (0 if none is below infinity): what a
/// scan in order that keeps a strictly smaller value finds. Each of `LANES` lanes keeps its own
/// first smallest, so that the loop runs on vector registers; the lanes then give the smallest
/// value, ties to the lowest place, and the rows past the last full chunk are scanned after.
fn nearest(dots: &[f32], norms: &[f32]) -> u32 {
    const LANES: usize = 16;
    let (mut val, mut at) = ([f32::INFINITY; LANES], [0u32; LANES]);
    let full = dots.len() / LANES * LANES;
    for (c, (dc, nc)) in dots[..full].chunks_exact(LANES).zip(norms[..full].chunks_exact(LANES)).enumerate() {
        for k in 0..LANES {
            let v = nc[k] - 2.0 * dc[k];
            let less = v < val[k];
            val[k] = if less { v } else { val[k] };
            at[k] = if less { (c * LANES + k) as u32 } else { at[k] };
        }
    }
    let mut best = (f32::INFINITY, 0u32);
    for k in 0..LANES {
        if val[k] < best.0 || (val[k] == best.0 && at[k] < best.1) {
            best = (val[k], at[k]);
        }
    }
    for (i, (&dot, &n)) in dots.iter().zip(norms).enumerate().skip(full) {
        if n - 2.0 * dot < best.0 {
            best = (n - 2.0 * dot, i as u32);
        }
    }
    best.1
}

/// Lloyd's k-means on a strided sample of `x` (n x cd); returns the centroids (lists x cd), of no
/// use if the build is cancelled meanwhile.
fn kmeans(x: &[f32], cd: usize, lists: usize, cancel: Option<&AtomicBool>) -> Vec<f32> {
    let n = x.len() / cd;
    let take = n.min(128 * lists);
    let sample: Vec<f32> = (0..take).flat_map(|i| x[(i * n / take) * cd..][..cd].iter().copied()).collect();
    let mut cent: Vec<f32> = (0..lists).flat_map(|i| sample[(i * take / lists) * cd..][..cd].iter().copied()).collect();
    let mut list = vec![0u32; take];
    for _ in 0..KM_ITERS {
        if stopped(cancel) {
            break;
        }
        assign(&sample, &cent, cd, &mut list);
        let (mut sum, mut count) = (vec![0f64; lists * cd], vec![0usize; lists]);
        for (row, &l) in sample.chunks_exact(cd).zip(&list) {
            count[l as usize] += 1;
            for (s, &v) in sum[l as usize * cd..][..cd].iter_mut().zip(row) {
                *s += v as f64;
            }
        }
        for l in 0..lists {
            // a list nobody chose keeps its centroid; it stays empty or picks rows up later
            if count[l] > 0 {
                for j in 0..cd {
                    cent[l * cd + j] = (sum[l * cd + j] / count[l] as f64) as f32;
                }
            }
        }
    }
    cent
}

/// The rows' leading rotated coordinates, kept as int8 on the rows' own steps (as the first level
/// codes them): what the lists are made from, at a quarter of what f32 would hold in memory.
struct Lead<'a> {
    codes: &'a [i8],
    step: &'a [f32],
}

impl Lead<'_> {
    fn rows(&self) -> usize {
        self.codes.len() / self.step.len()
    }
    /// The given rows, decoded, one after another.
    fn gather(&self, rows: impl Iterator<Item = usize>) -> Vec<f32> {
        let cd = self.step.len();
        rows.flat_map(|r| self.codes[r * cd..][..cd].iter().zip(self.step).map(|(&c, &s)| c as f32 * s)).collect()
    }
    /// Each row's list for all rows, by `assign` a block of decoded rows at a time (until the build
    /// is cancelled).
    fn assign(&self, cent: &[f32], out: &mut [u32], cancel: Option<&AtomicBool>) {
        for (b, ob) in out.chunks_mut(BLOCK).enumerate() {
            if stopped(cancel) {
                return;
            }
            assign(&self.gather(b * BLOCK..b * BLOCK + ob.len()), cent, self.step.len(), ob);
        }
    }
}

/// Second lists for `share` of the rows: (row, list) pairs.
///
/// A search misses a row when the query lies on the far side of the row from its list's centre:
/// the residual row - centre then points away from the query, and the list ranks low. A second
/// list covers for that when its own residual is short and points another way, which is SOAR's
/// loss, |r'|^2 + lambda (r . r' / |r|)^2, taken over the lists nearest the row's own. The rows
/// that get a copy are those for which that loss is smallest against their first residual: the
/// ones a second list serves best.
fn second_lists(x: &Lead, cent: &[f32], list: &[u32], share: f32) -> Vec<(u32, u32)> {
    let cd = x.step.len();
    let (n, lists) = (list.len(), cent.len() / cd);
    let want = ((n as f64 * share as f64) as usize).min(n);
    if want == 0 || lists < 2 {
        return Vec::new();
    }
    let mut rows_of: Vec<Vec<u32>> = vec![Vec::new(); lists];
    list.iter().enumerate().for_each(|(r, &l)| rows_of[l as usize].push(r as u32));
    let dist = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(p, q)| (p - q) * (p - q)).sum() };
    let mut best: Vec<(f32, u32, u32)> = (0..lists)
        .into_par_iter()
        .flat_map_iter(|l| {
            let mut by: Vec<(f32, usize)> = (0..lists).filter(|&h| h != l).map(|h| (dist(&cent[l * cd..][..cd], &cent[h * cd..][..cd]), h)).collect();
            let near = SECOND_LISTS.min(by.len());
            by.select_nth_unstable_by(near - 1, |a, b| a.partial_cmp(b).unwrap());
            let (mine, own) = (&rows_of[l], &cent[l * cd..][..cd]);
            let out: Vec<(f32, u32, u32)> = mine
                .iter()
                .map(|&r| {
                    let row = &x.gather(std::iter::once(r as usize))[..];
                    let first: f32 = dist(row, own).max(f32::MIN_POSITIVE);
                    let loss = |h: usize| {
                        let other = &cent[h * cd..][..cd];
                        let (mut len, mut along) = (0f32, 0f32);
                        for j in 0..cd {
                            len += (row[j] - other[j]) * (row[j] - other[j]);
                            along += (row[j] - own[j]) * (row[j] - other[j]);
                        }
                        len + ALONG * along * along / first
                    };
                    let (score, h) = by[..near].iter().map(|&(_, h)| (loss(h), h)).min_by(|a, b| a.partial_cmp(b).unwrap()).unwrap();
                    (score / first, r, h as u32)
                })
                .collect();
            out
        })
        .collect();
    if want < best.len() {
        best.select_nth_unstable_by(want - 1, |a, b| a.partial_cmp(b).unwrap());
        best.truncate(want);
    }
    best.into_iter().map(|(_, r, h)| (r, h)).collect()
}

/// Centres for about `lists` lists of the rows `x` (n x cd), and each row's list.
///
/// Few lists: Lloyd's k-means, every row against every centre. Many: that would cost rows x lists,
/// so the rows are first split into about sqrt(lists) groups, each group into its share of the
/// lists, and then Lloyd's steps run over all the lists with each row compared only with the
/// centres that came from the few groups nearest its own (splitting alone leaves lists a quarter
/// worse than flat k-means; the steps after it close that). Lists of a group are numbered together,
/// so lists that are near each other are stored near each other.
/// (Of no use if the build is cancelled meanwhile: it then stops sooner.)
fn partition(x: &Lead, lists: usize, cancel: Option<&AtomicBool>) -> (Vec<f32>, Vec<u32>) {
    let (n, cd) = (x.rows(), x.step.len());
    let mut list = vec![0u32; n];
    let gather = |rows: &[u32]| -> Vec<f32> { x.gather(rows.iter().map(|&r| r as usize)) };
    // The groups (one, when the lists are few), the rows of each, and each group's lists.
    let groups = if lists <= FLAT_LISTS { 1 } else { (lists as f64).sqrt().round() as usize };
    let group_cent = if groups == 1 { x.gather(0..1) } else { let take = n.min(128 * groups); kmeans(&x.gather((0..take).map(|i| i * n / take)), cd, groups, cancel) };
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); groups];
    if groups == 1 {
        members[0] = (0..n as u32).collect();
    } else {
        let mut group = vec![0u32; n];
        x.assign(&group_cent, &mut group, cancel);
        if stopped(cancel) {
            // (the rows not yet assigned are all in group 0, whose rows would be gathered next)
            return (Vec::new(), Vec::new());
        }
        group.iter().enumerate().for_each(|(r, &g)| members[g as usize].push(r as u32));
    }
    // Each group into its share of the lists (at least one, none for an empty group).
    let parts: Vec<Vec<f32>> = members.par_iter().map(|rows| if rows.is_empty() || stopped(cancel) { Vec::new() } else { kmeans(&gather(rows), cd, ((lists * rows.len()) as f64 / n as f64).round().max(1.0) as usize, cancel) }).collect();
    if stopped(cancel) {
        return (Vec::new(), Vec::new());
    }
    let count: Vec<usize> = parts.iter().map(|p| p.len() / cd).collect();
    let first: Vec<usize> = count.iter().scan(0, |at, c| { *at += c; Some(*at - c) }).collect();
    let mut cent: Vec<f32> = parts.concat();
    drop(parts);
    let total = cent.len() / cd;
    // The groups whose lists a row of group g is compared with: the nearest few, itself first.
    let near: Vec<Vec<usize>> = (0..groups)
        .map(|g| {
            let mut by: Vec<(f32, usize)> = (0..groups).map(|h| (group_cent[g * cd..][..cd].iter().zip(&group_cent[h * cd..][..cd]).map(|(a, b)| (a - b) * (a - b)).sum(), h)).collect();
            by.sort_by(|a, b| a.partial_cmp(b).unwrap());
            by.iter().take(NEAR_GROUPS).map(|&(_, h)| h).filter(|&h| count[h] > 0).collect()
        })
        .collect();
    // Each row to the nearest of the centres its group is compared with.
    let place = |cent: &[f32], list: &mut [u32]| {
        let assigned: Vec<Vec<u32>> = (0..groups)
            .into_par_iter()
            .map(|g| {
                let (rows, mut out) = (&members[g], vec![0u32; members[g].len()]);
                if rows.is_empty() || stopped(cancel) {
                    return out;
                }
                let candidates: Vec<f32> = near[g].iter().flat_map(|&h| cent[first[h] * cd..][..count[h] * cd].iter().copied()).collect();
                assign(&gather(rows), &candidates, cd, &mut out);
                // from a place among the candidates to a list number
                let starts: Vec<usize> = near[g].iter().scan(0, |at, &h| { *at += count[h]; Some(*at - count[h]) }).collect();
                for o in out.iter_mut() {
                    let at = starts.partition_point(|&s| s <= *o as usize) - 1;
                    *o = (first[near[g][at]] + *o as usize - starts[at]) as u32;
                }
                out
            })
            .collect();
        for (rows, lists_of) in members.iter().zip(&assigned) {
            rows.iter().zip(lists_of).for_each(|(&r, &l)| list[r as usize] = l);
        }
    };
    // Each centre to the mean of the rows in its list.
    let settle = |list: &[u32], cent: &mut [f32]| {
        let (mut sum, mut mass) = (vec![0f64; total * cd], vec![0f64; total]);
        for (b, lb) in list.chunks(BLOCK).enumerate() {
            for (row, &l) in x.gather(b * BLOCK..b * BLOCK + lb.len()).chunks_exact(cd).zip(lb) {
                mass[l as usize] += 1.0;
                sum[l as usize * cd..][..cd].iter_mut().zip(row).for_each(|(s, &v)| *s += v as f64);
            }
        }
        // (a list nobody chose keeps its centre; it stays empty or picks rows up later)
        for l in (0..total).filter(|&l| mass[l] > 0.0) {
            (0..cd).for_each(|j| cent[l * cd + j] = (sum[l * cd + j] / mass[l]) as f32);
        }
    };
    if groups > 1 {
        for _ in 0..ROUNDS {
            if stopped(cancel) {
                break;
            }
            place(&cent, &mut list);
            settle(&list, &mut cent);
        }
    }
    place(&cent, &mut list);
    (cent, list)
}

/// An upper bound on |b_out|^2, the part of a row b that the basis B (as stored, its rows the
/// coded coordinates) does not account for: b_out = b - B'y with y = B b, so that
/// <a, b> = <B a, y> + <a, b_out> exactly, for any B. With M = B B' and |M - I| <= kappa,
/// |b_out|^2 = |b|^2 - 2|y|^2 + y'My <= |b|^2 - (1 - kappa)|y|^2. `moved` is how far the given y
/// may lie from B b (nothing when it was computed in f64). The same holds for a query a, and
/// |<a, b_out>| <= |a_out| |b_out| + kappa |B a| |y|: the second term is in the scan's guard.
pub(crate) fn uncoded(y: &[f64], norm2: f64, kappa: f64, moved: f64) -> f64 {
    let seen = (y.iter().map(|v| v * v).sum::<f64>().sqrt() - moved).max(0.0);
    (norm2 - (1.0 - kappa) * seen * seen).max(0.0) * (1.0 + 1e-9)
}

/// What one row keeps: its codes for every level (int8, or -7..=7 for a level of 4 bits, one a
/// coordinate: not packed), then per level (l1, err, rho), and |row - mean|^2 / 2 (`norm2` over
/// two: the norm before rotation, which is the one the distance identity uses). rho, what lies
/// past a level, takes in the coordinates that have no codes (`uncoded`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode(y: &[f64], norm2: f64, kappa: f64, moved: f64, step: &[f32], levels: &[usize], bits: &[usize], codes: &mut [i8], numbers: &mut [f32]) {
    // A norm as an f32 that is not below it: the f64 sum and square root are within a few 1e-16 of
    // exact, the cast rounds to nearest, and one step up covers both.
    let up = |sum_of_squares: f64| ((sum_of_squares.sqrt() * (1.0 + 1e-12)) as f32).next_up();
    // |y[hi..]|^2 for each level, summed from the far end so nothing is lost to cancellation.
    let mut ends: Vec<usize> = levels.iter().scan(0, |at, w| { *at += w; Some(*at) }).collect();
    let mut tails = vec![0f64; levels.len()];
    let mut tail = uncoded(y, norm2, kappa, moved);
    for i in (0..levels.len()).rev() {
        tails[i] = tail;
        tail += y[ends[i] - levels[i]..ends[i]].iter().map(|v| v * v).sum::<f64>();
    }
    ends.clear();
    let mut lo = 0;
    for (i, &w) in levels.iter().enumerate() {
        let (mut e2, mut l1) = (0f64, 0u32);
        let most = if bits[i] == 4 { 7.0 } else { 127.0 };
        for j in lo..lo + w {
            let c = (y[j] / step[j] as f64).round().clamp(-most, most);
            codes[j] = c as i8;
            let e = y[j] - c * step[j] as f64;
            e2 += e * e;
            l1 += c.abs() as u32;
        }
        lo += w;
        (numbers[3 * i], numbers[3 * i + 1], numbers[3 * i + 2]) = (l1 as f32, up(e2), up(tails[i]));
    }
    numbers[3 * levels.len()] = ((norm2 / 2.0) as f32).next_down();
}

/// A row's sketch: bit i of byte i / 8 is the sign of the row's offset from its list's centre in
/// rotated coordinate i (past the centre's coordinates, of the coordinate itself), for `dims`
/// coordinates, and four numbers. With s the signs as +-1:
/// kappa = |offset|^2 / <offset, s>, the multiple of s whose product with a query's offset from
/// the centre is right when the query sits where the row does, and is off by no more on average
/// for the rows near it: the rows a search is after (the multiple that is best over all queries
/// reads those low: measured, by 2.3 of its own standard deviations);
/// base, what is left of <A, B> - |b|^2 / 2 that no query changes once the list's
/// <A, centre> - |centre|^2 / 2 and kappa <A, s> are taken out;
/// eps = |offset - kappa s| / sqrt(dims): the standard deviation of what kappa <A - centre, s>
/// gets wrong, per unit of the query's distance from the centre (measured: 0.98 of it);
/// rho, the length of the row past the sketch's coordinates (coded or not).
pub(crate) fn sketch(y: &[f64], norm2: f64, basis_kappa: f64, centre: &[f32], half_centre: f32, dims: usize, bits: &mut [u8]) -> [f32; 4] {
    let offset = |i: usize| y[i] - centre.get(i).map_or(0.0, |&c| c as f64);
    let (mut r2, mut r1) = (0f64, 0f64);
    bits.fill(0);
    for i in 0..dims {
        bits[i / 8] |= ((offset(i) >= 0.0) as u8) << (i % 8);
        r2 += offset(i) * offset(i);
        r1 += offset(i).abs();
    }
    let kappa = if r1 > 0.0 { r2 / r1 } else { 0.0 };
    let (mut miss, mut along) = (0f64, 0f64);
    for i in 0..dims {
        let q = offset(i) - kappa * if offset(i) >= 0.0 { 1.0 } else { -1.0 };
        miss += q * q;
        along += centre.get(i).map_or(0.0, |&c| c as f64) * q;
    }
    let rho = (y[dims..].iter().map(|v| v * v).sum::<f64>() + uncoded(y, norm2, basis_kappa, 0.0)).sqrt();
    [kappa as f32, (half_centre as f64 + along - norm2 / 2.0) as f32, (miss / dims as f64).sqrt() as f32, rho as f32]
}

pub(crate) fn bytes_of<T>(v: &[T]) -> &[u8] {
    // SAFETY: plain data viewed as its bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), size_of_val(v)) }
}

/// How a segment lays out its rows' levels (`layout`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Layout {
    /// A section a level, its rows side by side (`MAGIC_04`, `MAGIC`).
    Sections,
    /// Every level of a row in the row's record (`MAGIC_06`, `MAGIC_07`): what builds with
    /// sketches wrote before `FirstTwice`. Read as before; written now only by tests, as a segment
    /// of that format.
    Records,
    /// Every level of a row in the row's record, as `Records`, and the rows' first level once more
    /// in a section of codes and one of numbers of its own, its rows side by side (`MAGIC_08`,
    /// `MAGIC_09`): what builds with sketches write.
    FirstTwice,
}

impl Layout {
    /// The layout of a segment of this magic.
    pub(crate) fn of(magic: u64) -> Layout {
        match magic {
            MAGIC_06 | MAGIC_07 => Layout::Records,
            MAGIC_08 | MAGIC_09 | MAGIC_10 => Layout::FirstTwice,
            _ => Layout::Sections,
        }
    }

    /// Whether rows lie in records.
    pub(crate) fn records(self) -> bool {
        self != Layout::Sections
    }

    /// Sections of the table before the read checks' (`check::SECTIONS`, where the segment keeps
    /// them), for `nl` levels: 12 + 4 nl, and in `FirstTwice` the first level's own two after them.
    pub(crate) fn sections(self, nl: usize) -> usize {
        12 + 4 * nl + if self == Layout::FirstTwice { 2 } else { 0 }
    }

    /// Its magic, with read checks or without, and with the basis's int16 copy (which only
    /// `FirstTwice` with read checks keeps: `MAGIC_10`) or without.
    fn magic(self, checks: bool, four: bool, short: bool) -> u64 {
        match (self, checks) {
            (Layout::Sections, _) => if four { MAGIC } else { MAGIC_04 },
            (Layout::Records, false) => MAGIC_06,
            (Layout::Records, true) => MAGIC_07,
            (Layout::FirstTwice, false) => MAGIC_08,
            (Layout::FirstTwice, true) => if short { MAGIC_10 } else { MAGIC_09 },
        }
    }
}

/// A segment's header words and section table, and its length in bytes: the header, the table,
/// then each array at a 64-byte boundary. `head` is the first eight words; the sections are the
/// mean, basis, steps, the centres' codes and numbers, the lists' offsets, the ids, each level's
/// codes and numbers; the copies' offsets, ids, own rows, codes and numbers; the sketches' offsets
/// and blocks (`sketch_bytes` of them). The magic is `layout`'s to pick (`head`'s first word is
/// not read), from `laid` (`Layout::magic`): in sections, with a level of 4 bits `MAGIC`, else
/// `MAGIC_04`. Outside `MAGIC_04` a level's word is its width with its bits above bit 32; in
/// `MAGIC_04` its width alone, as before 4-bit levels. Words 16 to 23 are the caller's to fill.
///
/// Where rows lie in records (`Layout::records`), the rows' levels lie in one run of records, a
/// row's after the row before's (see `record_bytes`): its numbers for every level, then its codes
/// for every level. Each level's two sections then say where row 0's codes and numbers are, and
/// that there are `n` rows; the step from a row's to the next's is a record. The copies keep a
/// section a level. In `Layout::FirstTwice` two more sections follow the sketches': the rows'
/// first level again, its codes and its numbers, row after row as in a section a level
/// (`first_at`).
///
/// With `checks` other than none (and rows in records), `MAGIC_07` or `MAGIC_09`: after those
/// sections, the read checks' (`check`): the sections read whole, per list (four u32 for CRCs,
/// eight u64 for sums), per row and per copy (a u32 a level for CRCs, a u64 for sums), which
/// `check::seal` fills once the rest is written. A row's first level has one checksum for both of
/// its places, which hold the same bytes.
///
/// With `short` (and read checks, in `Layout::FirstTwice`), `MAGIC_10`: one more section after
/// the checks', of `scan::short_section_bytes(dp, d)` bytes, for the basis's int16 copy, which the
/// caller writes (`short_at`) before the segment is sealed. Elsewhere `short` is ignored.
#[allow(clippy::too_many_arguments)]
pub(crate) fn layout(head: [u64; 8], levels: &[usize], bits: &[usize], n: usize, n2: usize, sketch_bytes: usize, laid: Layout, kind: CheckKind, short: bool) -> (Vec<u64>, usize) {
    let (d, dp, lists, cd, nl) = (head[2] as usize, head[3] as usize, head[4] as usize, head[5] as usize, levels.len());
    let row = |i: usize| levels[i] * bits[i] / 8; // code bytes a row
    let checks = kind != CheckKind::None && laid.records();
    let short = short && checks && laid == Layout::FirstTwice;
    // (per list four u32 for CRCs, eight u64 for sums: `check::Stored`; per row and level a u32 or a u64)
    let (list_bytes, unit_bytes) = if kind == CheckKind::Sums { (64, 8) } else { (16, 4) };
    let sections = laid.sections(nl) + if checks { crate::check::SECTIONS } else { 0 } + short as usize;
    let mut words = vec![0u64; FIXED + 2 * sections];
    words[..8].copy_from_slice(&head);
    let four = bits.iter().any(|&b| b != 8);
    words[0] = laid.magic(checks, four, short);
    levels.iter().zip(bits).enumerate().for_each(|(i, (&w, &b))| words[8 + i] = if words[0] != MAGIC_04 { w as u64 | (b as u64) << 32 } else { w as u64 });
    let mut at = (8 * words.len()).next_multiple_of(64);
    let mut next = 0; // the next section
    // the next section: its bytes and elements
    fn put_at(words: &mut [u64], at: &mut usize, next: &mut usize, bytes: usize, len: usize) {
        (words[FIXED + 2 * *next], words[FIXED + 2 * *next + 1]) = (*at as u64, len as u64);
        *at = (*at + bytes).next_multiple_of(64);
        *next += 1;
    }
    macro_rules! put {
        ($words:expr, $bytes:expr, $len:expr) => {
            put_at($words, &mut at, &mut next, $bytes, $len)
        };
    }
    for (bytes, len) in [(4 * d, d), (4 * dp * d, dp * d), (4 * dp, dp), (lists * cd, lists * cd), (16 * lists, lists), (8 * (lists + 1), lists + 1), (8 * n, n)] {
        put!(&mut words, bytes, len);
    }
    if laid.records() {
        let (region, rec) = (at, crate::record_bytes((0..nl).map(row)));
        let mut code_at = region + 16 * nl;
        for i in 0..nl {
            (words[FIXED + 2 * (7 + 2 * i)], words[FIXED + 2 * (7 + 2 * i) + 1]) = (code_at as u64, n as u64);
            (words[FIXED + 2 * (8 + 2 * i)], words[FIXED + 2 * (8 + 2 * i) + 1]) = ((region + 16 * i) as u64, n as u64);
            code_at += row(i);
        }
        at = (region + n * rec).next_multiple_of(64);
        next += 2 * nl;
    } else {
        (0..nl).for_each(|i| {
            put!(&mut words, n * row(i), n * row(i)); // codes
            put!(&mut words, 16 * n, n); // the rows' four numbers
        });
    }
    for (bytes, len) in [(8 * (lists + 1), lists + 1), (8 * n2, n2), (4 * n2, n2)] {
        put!(&mut words, bytes, len);
    }
    (0..nl).for_each(|i| {
        put!(&mut words, n2 * row(i), n2 * row(i));
        put!(&mut words, 16 * n2, n2);
    });
    put!(&mut words, 8 * (lists + 1), lists + 1);
    put!(&mut words, sketch_bytes, sketch_bytes);
    if laid == Layout::FirstTwice {
        put!(&mut words, n * row(0), n * row(0)); // the first level's codes again
        put!(&mut words, 16 * n, n); // and its numbers
    }
    if checks {
        put!(&mut words, 8 * crate::check::SMALL, crate::check::SMALL);
        put!(&mut words, list_bytes * lists, lists);
        put!(&mut words, unit_bytes * n * nl, n * nl);
        put!(&mut words, unit_bytes * n2 * nl, n2 * nl);
    }
    if short {
        let b = crate::scan::short_section_bytes(dp, d);
        put!(&mut words, b, b);
    }
    assert_eq!(next, sections);
    (words, at)
}

/// Where a segment laid out by `layout` keeps the basis's int16 copy, if it does (`MAGIC_10`):
/// the byte offset of its section, the last in the table.
pub(crate) fn short_at(words: &[u64]) -> Option<usize> {
    (words[0] == MAGIC_10).then(|| words[FIXED + 2 * (crate::table_sections(MAGIC_10, words[6] as usize) - 1)] as usize)
}

/// Where a segment laid out by `layout` keeps row p's codes and numbers of level `li`: byte
/// offsets in its bytes.
#[inline(always)]
pub(crate) fn row_at(words: &[u64], li: usize, p: usize) -> (usize, usize) {
    let nl = words[6] as usize;
    let (codes, numbers) = (words[FIXED + 2 * (7 + 2 * li)] as usize, words[FIXED + 2 * (8 + 2 * li)] as usize);
    if Layout::of(words[0]).records() {
        let rec = crate::record_bytes((0..nl).map(|i| ((words[8 + i] & 0xffff_ffff) * (words[8 + i] >> 32) / 8) as usize));
        (codes + p * rec, numbers + p * rec)
    } else {
        let w = (words[8 + li] & 0xffff_ffff) as usize * if words[0] == MAGIC_04 { 8 } else { (words[8 + li] >> 32) as usize } / 8;
        (codes + p * w, numbers + 16 * p)
    }
}

/// Where a segment laid out by `layout` keeps row p's codes and numbers of level `li` a second
/// time, if it does: the first level's own sections in `Layout::FirstTwice`. Byte offsets in its
/// bytes; what is written at `row_at` is written here too.
#[inline(always)]
pub(crate) fn first_at(words: &[u64], li: usize, p: usize) -> Option<(usize, usize)> {
    let nl = words[6] as usize;
    (li == 0 && Layout::of(words[0]) == Layout::FirstTwice).then(|| {
        let at = Layout::FirstTwice.sections(nl) - 2;
        let w = (words[8] & 0xffff_ffff) as usize; // (int8 codes: the first level's)
        (words[FIXED + 2 * at] as usize + p * w, words[FIXED + 2 * (at + 1)] as usize + 16 * p)
    })
}

/// Builds a segment over `vectors` (`ids.len()` rows of `d` floats, row-major); row i is named `ids[i]`.
pub fn build(vectors: &[f32], d: usize, ids: &[u64], o: &BuildOptions) -> io::Result<Vec<u8>> {
    // A vector of bytes may start at any address (glibc's malloc aligns it to 16; an allocator need
    // not), and read checks are made from a view of the segment, aligned to 8: it is built from
    // the first address that is, and moved to the front.
    struct FromAligned(Vec<u8>, usize);
    impl AsMut<[u8]> for FromAligned {
        fn as_mut(&mut self) -> &mut [u8] {
            &mut self.0[self.1..]
        }
    }
    let mut len = 0;
    let FromAligned(mut bytes, at) = build_to(vectors, d, ids, o, |n| {
        len = n;
        let bytes = vec![0u8; n + 7];
        let at = (bytes.as_ptr() as usize).wrapping_neg() % 8;
        Ok(FromAligned(bytes, at))
    })?;
    if at > 0 {
        bytes.copy_within(at..at + len, 0);
    }
    bytes.truncate(len);
    Ok(bytes)
}

/// `build`, into a buffer the host makes: `make(len)` returns zeroed bytes, at least `len` of them
/// (a map of a file, say, so the segment costs page cache rather than memory), of which the
/// segment takes the first `len`. They must be aligned to 8 where the segment keeps read checks
/// (`BuildOptions::checks`), which are made from a view of them: an error otherwise.
pub fn build_to<B: AsMut<[u8]>>(vectors: &[f32], d: usize, ids: &[u64], o: &BuildOptions, make: impl FnOnce(usize) -> io::Result<B>) -> io::Result<B> {
    let n = ids.len();
    if d == 0 || n == 0 || vectors.len() != n * d {
        return Err(invalid(format!("{} floats are not {n} rows of {d}", vectors.len())));
    }
    build_rows(&Slice { vectors, d }, ids, o, make)
}

/// `build_to`, over rows read through `Rows` (row i is named `ids[i]`): the same segment, byte for
/// byte, as `build_to` makes of the same floats in a slice. Rows that are not all finite are
/// refused (as soon as one is read, before `make` is called).
pub fn build_rows<R: Rows + ?Sized, B: AsMut<[u8]>>(input: &R, ids: &[u64], o: &BuildOptions, make: impl FnOnce(usize) -> io::Result<B>) -> io::Result<B> {
    build_laid(input, ids, o, make, Layout::FirstTwice)
}

/// `build`, its rows laid out as `laid` says where they lie in records: a segment of the format
/// before `MAGIC_08` (`Layout::Records`), which builds no longer write, for tests that read one.
#[cfg(test)]
pub(crate) fn build_as(vectors: &[f32], d: usize, ids: &[u64], o: &BuildOptions, laid: Layout) -> io::Result<Vec<u8>> {
    build_laid(&Slice { vectors, d }, ids, o, |len| Ok(vec![0u8; len]), laid)
}

/// `build_rows`, its rows laid out as `laid` says where they lie in records (`BuildOptions::records`
/// and sketches): tests make segments of the format before `MAGIC_08` (`Layout::Records`) so.
pub(crate) fn build_laid<R: Rows + ?Sized, B: AsMut<[u8]>>(input: &R, ids: &[u64], o: &BuildOptions, make: impl FnOnce(usize) -> io::Result<B>, laid: Layout) -> io::Result<B> {
    let (n, d) = (ids.len(), input.dim());
    if d == 0 || n == 0 || input.len() != n {
        return Err(invalid(format!("{} rows of {d} floats are not the {n} rows named", input.len())));
    }
    let full = d.div_ceil(16) * 16;
    let mut levels = if o.levels.is_empty() { default_levels(full) } else { o.levels.clone() };
    if levels.is_empty() || levels.len() > MAX_LEVELS || levels.iter().sum::<usize>() > full || levels.iter().any(|w| w % 16 != 0 || *w == 0) || !FIRST_PIECES.contains(&(levels[0] / 16)) {
        return Err(invalid(format!("levels {levels:?} are not multiples of 16 covering at most {full} coordinates (first level: one of {FIRST_PIECES:?} x 16)")));
    }
    let mut bits = if o.bits.is_empty() { vec![8; levels.len()] } else { o.bits.clone() };
    if bits.len() != levels.len() || bits[0] != 8 || bits.iter().zip(&levels).any(|(&b, &w)| !(b == 8 || (b == 4 && w % 32 == 0))) {
        return Err(invalid(format!("bits {bits:?} are not one per level of {levels:?}, each 8 or 4 (4 only past the first level, on a width that is a multiple of 32)")));
    }
    let lists = if o.lists == 0 { (n / ROWS_PER_LIST).max(1) } else { o.lists }.min(n);
    let cancel = o.cancel.as_deref();

    // The mean, then the covariance of a strided sample, in f64.
    let mut buf = Vec::with_capacity(BLOCK * d);
    let mut v = vec![0f32; d];
    let mut mean64 = vec![0f64; d];
    for s in (0..n).step_by(BLOCK) {
        check(cancel)?;
        block(input, s..(s + BLOCK).min(n), o.metric, None, &mut v, &mut buf)?;
        for row in buf.chunks_exact(d) {
            mean64.iter_mut().zip(row).for_each(|(m, v)| *m += v);
        }
    }
    let mean: Vec<f32> = mean64.iter().map(|m| (m / n as f64) as f32).collect();
    let stride = (n / 100_000).max(1);
    let sampled: Vec<usize> = (0..n).step_by(stride).collect();
    let mut cov = Mat::<f64>::zeros(d, d);
    for chunk in sampled.chunks(BLOCK) {
        check(cancel)?;
        block(input, chunk.iter().copied(), o.metric, Some(&mean), &mut v, &mut buf)?;
        let a = MatRef::from_row_major_slice(&buf, chunk.len(), d);
        matmul(cov.as_mut(), Accum::Add, a.transpose(), a, 1.0 / sampled.len() as f64, threads());
    }
    check(cancel)?;
    #[cfg(not(miri))]
    let evd = cov.as_ref().self_adjoint_eigen(Side::Lower).map_err(|e| io::Error::other(format!("eigendecomposition failed: {e:?}")))?;
    check(cancel)?;
    #[cfg(not(miri))]
    let (u, s) = (evd.U(), evd.S().column_vector());
    #[cfg(miri)]
    let (u, s) = crate::miri::eigen(&cov);
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&a, &b| s[b].partial_cmp(&s[a]).unwrap());
    if o.levels.is_empty() && o.rest > 0.0 {
        // Codes stop where what is left holds under `rest` of the variance (never inside the
        // first level, nor short of the coordinates the lists are made on).
        let all: f64 = order.iter().map(|&e| s[e].max(0.0)).sum();
        let mut left = all;
        let enough = order.iter().position(|&e| { left -= s[e].max(0.0); left <= o.rest as f64 * all }).map_or(d, |i| i + 1);
        let coded = enough.next_multiple_of(16).clamp(levels[0].max(KM_DIMS.min(full)), full);
        let mut at = 0;
        // (a level of 4 bits cut short keeps a multiple of 32: one more piece of 16 if that fits, else 8 bits)
        let kept: Vec<(usize, usize)> = levels.iter().zip(&bits).map(|(&w, &b)| {
            let mut kept = w.min(coded.saturating_sub(at));
            let b = if b == 4 && kept % 32 != 0 { if kept + 16 <= w && at + kept + 16 <= full { kept += 16; 4 } else { 8 } } else { b };
            at += kept;
            (kept, b)
        }).filter(|&(w, _)| w > 0).collect();
        (levels, bits) = kept.into_iter().unzip();
    }
    if o.four_bit_tail && o.bits.is_empty() {
        (levels, bits) = four_bit_tail(&levels);
    }
    // dp: the rotated coordinates that are coded. (All of them, rounded up to 16, unless some were left out above.)
    let dp: usize = levels.iter().sum();
    let cd = KM_DIMS.min(dp);
    // The basis as stored: row i is the i-th principal direction; rows past d are zero padding.
    let mut basis = vec![0f32; dp * d];
    let mut step = vec![1f32; dp];
    let four: Vec<bool> = levels.iter().zip(&bits).flat_map(|(&w, &b)| std::iter::repeat_n(b == 4, w)).collect();
    for (i, &e) in order.iter().enumerate().take(dp) {
        for j in 0..d {
            basis[i * d + j] = u[(j, e)] as f32;
        }
        // (as before 4-bit levels, the sigma times the clip, then over the largest code: an int8 level's steps are those builds wrote)
        let (clip, most) = if four[i] { (CLIP4, 7.0) } else { (o.clip, 127.0) };
        step[i] = (s[e].max(0.0).sqrt() as f32 * clip / most).max(f32::MIN_POSITIVE);
    }
    let sk = match o.sketch {
        Some(0) => 0,
        Some(dims) => dims.clamp(cd, dp) / 16 * 16,
        None => {
            // the variance past each coordinate, as a share of all of it
            let all: f64 = order.iter().map(|&e| s[e].max(0.0)).sum();
            let mut rest = all;
            let enough = order.iter().position(|&e| { rest -= s[e].max(0.0); rest <= SKETCH_REST * all }).map_or(d, |i| i + 1);
            enough.next_multiple_of(64).clamp(cd, dp)
        }
    };
    let basis64: Vec<f64> = basis.iter().map(|&v| v as f64).collect();
    // |I - B B'| over the basis's real rows (Frobenius, so at least the spectral norm): how far
    // they are from orthonormal, which is what treating them so can cost (see `uncoded`).
    let real = dp.min(d);
    let mut gram = Mat::<f64>::zeros(real, real);
    let b = MatRef::from_row_major_slice(&basis64[..real * d], real, d);
    matmul(gram.as_mut(), Accum::Replace, b, b.transpose(), 1.0, threads());
    let kappa = (0..real).flat_map(|i| (0..real).map(move |j| (i, j))).map(|(i, j)| (gram[(i, j)] - (i == j) as u8 as f64).powi(2)).sum::<f64>().sqrt();

    // Pass 1: rotate every row onto the leading coordinates (the basis's first cd rows), partition on them.
    let mut rot = vec![0f64; BLOCK * cd];
    let mut lead = vec![0i8; n * cd];
    for s in (0..n).step_by(BLOCK) {
        check(cancel)?;
        let rows = s..(s + BLOCK).min(n);
        block(input, rows.clone(), o.metric, Some(&mean), &mut v, &mut buf)?;
        let y = &mut rot[..rows.len() * cd];
        times_transposed_f64(&buf, &basis64[..cd * d], d, y);
        for (r, row) in rows.zip(y.chunks_exact(cd)) {
            lead[r * cd..][..cd].iter_mut().zip(row).zip(&step).for_each(|((o, &v), &s)| *o = (v / s as f64).round().clamp(-127.0, 127.0) as i8);
        }
    }
    let x = Lead { codes: &lead, step: &step[..cd] };
    let (cent, list) = partition(&x, lists, cancel);
    check(cancel)?;
    let lists = cent.len() / cd; // what the partition made of the number asked for
    let second = second_lists(&x, &cent, &list, o.copies);
    check(cancel)?;
    // The centres as the scan reads them: int8 on the rows' own steps, and |centre|^2 / 2.
    let cent_codes: Vec<i8> = cent.iter().enumerate().map(|(i, &c)| (c / step[i % cd]).round().clamp(-127.0, 127.0) as i8).collect();
    let cent_meta: Vec<[f32; 4]> = cent.chunks_exact(cd).map(|c| [0.0, 0.0, 0.0, c.iter().map(|v| v * v).sum::<f32>() / 2.0]).collect();
    // (as the scan decodes them: what the rows' sketches are taken about)
    let decoded: Vec<f32> = cent_codes.iter().enumerate().map(|(i, &c)| c as f32 * step[i % cd]).collect();
    let within = o.order.then(|| order_lists(&x, &list, lists, cancel));
    check(cancel)?;
    drop(lead);
    let mut off = vec![0u64; lists + 1];
    list.iter().for_each(|&l| off[l as usize + 1] += 1);
    (0..lists).for_each(|i| off[i + 1] += off[i]);
    // Sketches go sixteen rows to a block, each list starting a block of its own.
    let mut sk_off = vec![0u64; lists + 1];
    (0..lists).for_each(|i| sk_off[i + 1] = sk_off[i] + if sk > 0 { (off[i + 1] - off[i]).div_ceil(16) } else { 0 });
    let (blocks, block_bytes) = (sk_off[lists] as usize, 2 * sk + 128);
    let place: Vec<usize> = match within {
        Some(within) => {
            let mut place = vec![0usize; n];
            for (l, rows) in within.iter().enumerate() {
                rows.iter().enumerate().for_each(|(j, &r)| place[r as usize] = off[l] as usize + j);
            }
            place
        }
        None => {
            let mut next = off.clone();
            list.iter()
                .map(|&l| {
                    next[l as usize] += 1;
                    next[l as usize] as usize - 1
                })
                .collect()
        }
    };
    // The copies, laid out as the rows are: by (second) list. `src` is each copy's own row.
    let n2 = second.len();
    let mut off2 = vec![0u64; lists + 1];
    second.iter().for_each(|&(_, l)| off2[l as usize + 1] += 1);
    (0..lists).for_each(|i| off2[i + 1] += off2[i]);
    let mut next2 = off2.clone();
    let mut copy_at = vec![u32::MAX; n]; // where a row's copy goes, if it has one
    let mut src = vec![0u32; n2];
    for &(r, l) in &second {
        let p = next2[l as usize] as usize;
        next2[l as usize] += 1;
        (copy_at[r as usize], src[p]) = (p as u32, place[r as usize] as u32);
    }

    // The bytes are laid out before the rows are encoded, so each row is written once, where it stays.
    let nl = levels.len();
    let small: [&[u8]; 6] = [bytes_of(&mean), bytes_of(&basis), bytes_of(&step), bytes_of(&cent_codes), bytes_of(&cent_meta), bytes_of(&off)];
    let laid = if o.records && sk > 0 { laid } else { Layout::Sections };
    // (the int16 copy of the basis, where asked and where the segment keeps read checks in
    // records with the first level twice: `MAGIC_10`; none where no bound is proved)
    let short = (o.short_basis && o.check_kind() != CheckKind::None && laid == Layout::FirstTwice).then(|| crate::scan::ShortMade::of(&basis, d)).flatten().map(|s| s.section());
    let (words, len) = layout([0, n as u64, d as u64, dp as u64, lists as u64, cd as u64, nl as u64, o.metric as u64], &levels, &bits, n, n2, blocks * block_bytes, laid, o.check_kind(), short.is_some());
    let (copies_at, sketch_at) = (7 + 2 * nl, 10 + 4 * nl);
    let start = |section: usize| words[FIXED + 2 * section] as usize;
    let mut made = make(len)?;
    let out = &mut made.as_mut()[..len];
    for (i, b) in small.iter().enumerate() {
        out[start(i)..][..b.len()].copy_from_slice(b);
    }
    out[start(copies_at)..][..8 * (lists + 1)].copy_from_slice(bytes_of(&off2));
    out[start(copies_at + 2)..][..4 * n2].copy_from_slice(bytes_of(&src));
    out[start(sketch_at)..][..8 * (lists + 1)].copy_from_slice(bytes_of(&sk_off));
    if let (Some(at), Some(b)) = (short_at(&words), &short) {
        out[at..][..b.len()].copy_from_slice(b);
    }

    // Pass 2: rotate again and encode each row straight into its place in list order.
    let mut coder = Coder::new(words, o.metric, kappa, &mean, basis64, &step, levels, bits, decoded, &cent_meta, &off, &sk_off, sk, cancel);
    let at = |r: usize| Placed { place: place[r], list: list[r] as usize, id: ids[r], copy: (copy_at[r] != u32::MAX).then_some(copy_at[r] as usize) };
    // (windows of places, each about o.window bytes of the segment, as the rows' share of it goes)
    let windows = if o.window == 0 { 1 } else { len.div_ceil(o.window).clamp(1, n) };
    if windows == 1 {
        coder.add(input, 0..n, at, out)?;
    } else {
        for w in 0..windows {
            let places = w * n / windows..(w + 1) * n / windows;
            coder.add(input, (0..n).filter(|&r| places.contains(&place[r])), &at, out)?;
        }
    }
    coder.finish(n2, out)?;
    if crate::checks_at(out) {
        crate::check::seal(out, o.check_kind())?;
    }
    Ok(made)
}

/// Each list's rows, in the order `BuildOptions::order` stores them: split at the median of their
/// projection on the direction they spread most along (a few steps of power iteration on their
/// leading coordinates as coded, about their mean), each half split the same way, until a part
/// has at most `ORDER_LEAF` rows. Rows a query is near lie near each other in the list then, so
/// the deeper levels a search reads of them share pages. (Plain f32 loops summed in a fixed order,
/// ties broken by row: the same order on every machine.)
fn order_lists(x: &Lead, list: &[u32], lists: usize, cancel: Option<&AtomicBool>) -> Vec<Vec<u32>> {
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); lists];
    list.iter().enumerate().for_each(|(r, &l)| members[l as usize].push(r as u32));
    let cd = x.step.len();
    members.par_iter_mut().for_each(|rows| {
        if rows.len() <= ORDER_LEAF || stopped(cancel) {
            return;
        }
        let v = x.gather(rows.iter().map(|&r| r as usize));
        let mut at: Vec<u32> = (0..rows.len() as u32).collect();
        split_rows(&v, cd, &mut at);
        *rows = at.iter().map(|&i| rows[i as usize]).collect();
    });
    members
}

/// `order_lists`' step: orders `at` (rows of `v`, `cd` coordinates each) by their projection on
/// their main direction, then each half the same way.
fn split_rows(v: &[f32], cd: usize, at: &mut [u32]) {
    let m = at.len();
    if m <= ORDER_LEAF {
        return;
    }
    let row = |i: u32| &v[i as usize * cd..][..cd];
    let mut mean = vec![0f32; cd];
    at.iter().for_each(|&i| mean.iter_mut().zip(row(i)).for_each(|(s, &x)| *s += x));
    mean.iter_mut().for_each(|s| *s /= m as f32);
    let along = |r: &[f32], u: &[f32]| -> f32 { r.iter().zip(&mean).zip(u).map(|((&x, &c), &d)| (x - c) * d).sum() };
    let far2 = |i: u32| -> f32 { row(i).iter().zip(&mean).map(|(&x, &c)| (x - c) * (x - c)).sum() };
    // (from the row farthest from the mean)
    let far = at.iter().copied().fold((f32::NEG_INFINITY, 0u32), |best, i| { let f = far2(i); if f > best.0 { (f, i) } else { best } }).1;
    let mut u: Vec<f32> = row(far).iter().zip(&mean).map(|(&x, &c)| x - c).collect();
    for _ in 0..ORDER_STEPS {
        let mut w = vec![0f32; cd];
        for &i in at.iter() {
            let r = row(i);
            let p = along(r, &u);
            w.iter_mut().zip(r).zip(&mean).for_each(|((s, &x), &c)| *s += p * (x - c));
        }
        let norm = w.iter().map(|s| s * s).sum::<f32>().sqrt();
        if !(norm > 0.0 && norm.is_finite()) {
            break; // (the rows are alike)
        }
        u = w.into_iter().map(|s| s / norm).collect();
    }
    let mut keys: Vec<(f32, u32)> = at.iter().map(|&i| (along(row(i), &u), i)).collect();
    keys.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    at.iter_mut().zip(&keys).for_each(|(a, k)| *a = k.1);
    let (lo, hi) = at.split_at_mut(m / 2);
    split_rows(v, cd, lo);
    split_rows(v, cd, hi);
}

/// Where `Coder::add` writes a row: its place (in list order), its list, its id, and the place of
/// its second copy, if it has one.
pub(crate) struct Placed {
    pub(crate) place: usize,
    pub(crate) list: usize,
    pub(crate) id: u64,
    pub(crate) copy: Option<usize>,
}

/// The build's second pass, which a segment made again from its model (`model::Reencoder`) runs
/// too: rows rotated in f64 (GEMM), encoded and sketched, each written straight into its place
/// (and its copy's); then what depends on every row (the sketches' units and numbers, the largest
/// distance from the mean, the header). Rows may come in any order and groups.
pub(crate) struct Coder<'m> {
    words: Vec<u64>,
    metric: Metric,
    kappa: f64,
    mean: &'m [f32],
    basis64: Vec<f64>,
    step: &'m [f32],
    levels: Vec<usize>,
    /// Bits of each level's codes (8, or 4: two coordinates a byte).
    bits: Vec<usize>,
    decoded: Vec<f32>,
    cent_meta: &'m [[f32; 4]],
    off: &'m [u64],
    sk_off: &'m [u64],
    sk: usize,
    cancel: Option<&'m AtomicBool>,
    /// Rotate by a plain loop instead of the GEMM (another order of summation, as another CPU's
    /// GEMM may use): a test of what that changes.
    pub(crate) plain: bool,
    /// The largest |row - mean| of the rows given (or more: `Model::reencoder`).
    pub(crate) bmax: f64,
    given: usize,
    sk_numbers: Vec<[f32; 4]>, // by place, until their largest are known
    /// The buffers of `add`, kept for its next call: new ones' pages would each be faulted in again.
    bufs: Option<CoderBufs>,
}

/// `Coder::add`'s buffers: a block's rows, rotated rows, and their codes, numbers and sketches.
struct CoderBufs {
    buf: Vec<f64>,
    v: Vec<f32>,
    rot: Vec<f64>,
    row_codes: Vec<i8>,
    row_numbers: Vec<f32>,
    row_bits: Vec<u8>,
    row_sketch: Vec<[f32; 4]>,
}

impl<'m> Coder<'m> {
    /// `words`: the segment's header and section table (`layout`); the rest, its model: `decoded`
    /// the centres as the scan decodes them, `off` and `sk_off` the lists' rows and sketch blocks.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(words: Vec<u64>, metric: Metric, kappa: f64, mean: &'m [f32], basis64: Vec<f64>, step: &'m [f32], levels: Vec<usize>, bits: Vec<usize>, decoded: Vec<f32>, cent_meta: &'m [[f32; 4]], off: &'m [u64], sk_off: &'m [u64], sk: usize, cancel: Option<&'m AtomicBool>) -> Coder<'m> {
        let n = *off.last().unwrap() as usize;
        Coder { words, metric, kappa, mean, basis64, step, levels, bits, decoded, cent_meta, off, sk_off, sk, cancel, plain: false, bmax: 0.0, given: 0, sk_numbers: vec![[0f32; 4]; if sk > 0 { n } else { 0 }], bufs: None }
    }

    /// Floats of a row.
    pub(crate) fn dims(&self) -> usize {
        self.mean.len()
    }

    fn start(&self, section: usize) -> usize {
        self.words[FIXED + 2 * section] as usize
    }

    /// Encodes `input`'s rows `rows`, row r where `at(r)` says, into `out` (the segment's bytes).
    pub(crate) fn add<R: Rows + ?Sized>(&mut self, input: &R, rows: impl IntoIterator<Item = usize>, at: impl Fn(usize) -> Placed, out: &mut [u8]) -> io::Result<()> {
        let (d, dp, nl, sk) = (self.mean.len(), self.levels.iter().sum::<usize>(), self.levels.len(), self.sk);
        let cd = self.decoded.len() / self.cent_meta.len().max(1);
        let (copies_at, sketch_at, block_bytes) = (7 + 2 * nl, 10 + 4 * nl, 2 * sk + 128);
        let CoderBufs { mut buf, mut v, mut rot, mut row_codes, mut row_numbers, mut row_bits, mut row_sketch } = self.bufs.take().unwrap_or_else(|| CoderBufs {
            buf: Vec::with_capacity(BLOCK * d),
            v: vec![0f32; d],
            rot: vec![0f64; BLOCK * dp],
            row_codes: vec![0i8; BLOCK * dp],
            row_numbers: vec![0f32; BLOCK * (3 * nl + 1)],
            row_bits: vec![0u8; BLOCK * (sk / 8)],
            row_sketch: vec![[0f32; 4]; BLOCK],
        });
        let (mut rows, mut rs) = (rows.into_iter(), Vec::with_capacity(BLOCK));
        loop {
            rs.clear();
            rs.extend(rows.by_ref().take(BLOCK));
            if rs.is_empty() {
                break;
            }
            check(self.cancel)?;
            block(input, rs.iter().copied(), self.metric, Some(self.mean), &mut v, &mut buf)?;
            let placed: Vec<Placed> = rs.iter().map(|&r| at(r)).collect();
            let norms: Vec<f64> = buf.par_chunks_exact(d).map(|a| a.iter().map(|v| v * v).sum()).collect();
            self.bmax = norms.iter().fold(self.bmax, |m, n2| m.max(n2.sqrt()));
            let y = &mut rot[..rs.len() * dp];
            if self.plain {
                for (yr, xr) in y.chunks_exact_mut(dp).zip(buf.chunks_exact(d)) {
                    for (k, o) in yr.iter_mut().enumerate() {
                        *o = xr.iter().zip(&self.basis64[k * d..][..d]).fold(0.0, |a, (x, b)| a + x * b);
                    }
                }
            } else {
                times_transposed_f64(&buf, &self.basis64, d, y);
            }
            let (kappa, step, levels, bits) = (self.kappa, self.step, &self.levels, &self.bits);
            (y.par_chunks_exact(dp), &norms, row_codes.par_chunks_exact_mut(dp), row_numbers.par_chunks_exact_mut(3 * nl + 1)).into_par_iter().for_each(|(y, &n2, c, m)| encode(y, n2, kappa, 0.0, step, levels, bits, c, m));
            if sk > 0 {
                let (decoded, cent_meta) = (&self.decoded, self.cent_meta);
                (y.par_chunks_exact(dp), &norms, &placed, row_bits.par_chunks_exact_mut(sk / 8), &mut row_sketch[..rs.len()]).into_par_iter().for_each(|(y, &n2, pl, bits, numbers)| {
                    *numbers = sketch(y, n2, kappa, &decoded[pl.list * cd..][..cd], cent_meta[pl.list][3], sk, bits);
                });
            }
            for (i, pl) in placed.iter().enumerate() {
                let (p, c, m) = (pl.place, &row_codes[i * dp..][..dp], &row_numbers[i * (3 * nl + 1)..][..3 * nl + 1]);
                if sk > 0 {
                    // byte v of the block holds, for its sixteen rows in turn, their bits of coordinates 8v..8v + 8
                    let at = p - self.off[pl.list] as usize;
                    let block = self.start(sketch_at + 1) + (self.sk_off[pl.list] as usize + at / 16) * block_bytes;
                    (0..sk / 8).for_each(|v| out[block + 16 * v + at % 16] = row_bits[i * (sk / 8) + v]);
                    self.sk_numbers[p] = row_sketch[i];
                }
                out[self.start(6) + 8 * p..][..8].copy_from_slice(&pl.id.to_ne_bytes());
                if let Some(p2) = pl.copy {
                    out[self.start(copies_at + 1) + 8 * p2..][..8].copy_from_slice(&pl.id.to_ne_bytes());
                }
                let mut lo = 0;
                for (li, (&w, &b)) in self.levels.iter().zip(&self.bits).enumerate() {
                    let numbers = [m[3 * li], m[3 * li + 1], m[3 * li + 2], m[3 * nl]];
                    let row = w * b / 8;
                    let put = |out: &mut [u8], at: usize| {
                        if b == 4 {
                            pack4(&c[lo..lo + w], &mut out[at..][..row]);
                        } else {
                            out[at..][..w].copy_from_slice(bytes_of(&c[lo..lo + w]));
                        }
                    };
                    for (codes_at, numbers_at) in std::iter::once(row_at(&self.words, li, p)).chain(first_at(&self.words, li, p)) {
                        put(out, codes_at);
                        out[numbers_at..][..16].copy_from_slice(bytes_of(&numbers));
                    }
                    if let Some(p2) = pl.copy {
                        put(out, self.start(copies_at + 3 + 2 * li) + p2 * row);
                        out[self.start(copies_at + 4 + 2 * li) + 16 * p2..][..16].copy_from_slice(bytes_of(&numbers));
                    }
                    lo += w;
                }
            }
            self.given += rs.len();
        }
        self.bufs = Some(CoderBufs { buf, v, rot, row_codes, row_numbers, row_bits, row_sketch });
        Ok(())
    }

    /// Writes what depends on every row given (rows never given count for nothing) and the
    /// header, with `n2` second copies.
    pub(crate) fn finish(mut self, n2: usize, out: &mut [u8]) -> io::Result<()> {
        let bmax = self.bmax;
        if self.given > 0 && !(1e-12..=1e12).contains(&bmax) {
            return Err(invalid(format!("the rows lie within {bmax:e} of their mean; the bounds need that between 1e-12 and 1e12 (rescale the vectors)")));
        }
        let (sk, lists, nl) = (self.sk, self.off.len() - 1, self.levels.len());
        if sk > 0 {
            // The sketches' numbers as 16-bit multiples of a unit each (their largest over 65535, or
            // 32767 for base, which has a sign): after a block's bits, sixteen kappa, then base, eps, rho.
            // eps and rho only ever widen an allowance, so they round up.
            let (blocks_at, block_bytes) = (self.start(10 + 4 * nl + 1), 2 * sk + 128);
            let top = |i: usize| self.sk_numbers.iter().fold(0f32, |m, v| m.max(v[i].abs())).max(f32::MIN_POSITIVE) as f64;
            let units = [top(0) / 65535.0, top(1) / 32767.0, top(2) / 65535.0, top(3) / 65535.0];
            let off = self.off;
            for l in 0..lists {
                let len = (off[l + 1] - off[l]) as usize;
                for at in 0..len.div_ceil(16) * 16 {
                    let slot = blocks_at + (self.sk_off[l] as usize + at / 16) * block_bytes + 2 * sk + 2 * (at % 16);
                    // (a lane past the list's last row: nothing, as far below any bar as base goes)
                    let raw = self.sk_numbers.get(off[l] as usize + at).filter(|_| at < len).map_or([0, i16::MIN as u16, 0, 0], |v| {
                        let unit = |i: usize| v[i] as f64 / units[i];
                        [unit(0).round() as u16, unit(1).round() as i16 as u16, unit(2).ceil() as u16, unit(3).ceil() as u16]
                    });
                    (0..4).for_each(|i| out[slot + 32 * i..][..2].copy_from_slice(&raw[i].to_ne_bytes()));
                }
            }
            (0..4).for_each(|i| self.words[20 + i] = units[i].to_bits());
        }
        (self.words[16], self.words[17], self.words[18], self.words[19]) = (self.kappa.to_bits(), bmax.to_bits(), n2 as u64, sk as u64);
        out[..8 * self.words.len()].copy_from_slice(bytes_of(&self.words));
        Ok(())
    }
}

/// The `k` rows of `input` nearest each of the rows `queries`, by exact distance (cosine: between
/// the rows' directions), the query's own row left out, nearest first; and with `keep` (bit r of
/// word r / 64 for row r), the `k` nearest of the rows it keeps as well (else empty lists).
///
/// One pass over the rows, a block at a time, for all the queries at once: a test of a search's
/// recall without a search of every row for each query, which reads the rows as many times as
/// there are queries. The pass ranks by f32 products and keeps `k + 8`; those are then ranked by
/// the f64 sum of squared differences, ties by row, so f32's rounding does not change the answer.
pub fn nearest_rows<R: Rows + ?Sized>(input: &R, queries: &[usize], k: usize, metric: Metric, keep: Option<&[u64]>, cancel: Option<&AtomicBool>) -> io::Result<(Vec<Vec<usize>>, Vec<Vec<usize>>)> {
    let (n, d, nq, m) = (input.len(), input.dim(), queries.len(), k + 8);
    if nq == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let (mut v, mut buf) = (vec![0f32; d], Vec::with_capacity(BLOCK * d));
    block(input, queries.iter().copied(), metric, None, &mut v, &mut buf)?;
    let q64 = buf.clone();
    let q32: Vec<f32> = q64.iter().map(|&x| x as f32).collect();
    let qn: Vec<f32> = q64.chunks_exact(d).map(|q| q.iter().map(|x| x * x).sum::<f64>() as f32).collect();
    // Each query's nearest so far, (distance, row), unordered, and the farthest of them once full.
    type Near = Vec<(f32, usize)>;
    let lists = if keep.is_some() { 2 } else { 1 };
    let mut near: Vec<Near> = vec![Vec::with_capacity(m + 1); lists * nq];
    let (mut x32, mut xn, mut dots) = (vec![0f32; BLOCK * d], vec![0f32; BLOCK], vec![0f32; nq * BLOCK]);
    for s in (0..n).step_by(BLOCK) {
        check(cancel)?;
        let b = (n - s).min(BLOCK);
        // (each row as `block` gives it, read on every thread)
        x32[..b * d].par_chunks_exact_mut(d).zip(&mut xn[..b]).enumerate().try_for_each_init(
            || vec![0f32; d],
            |v, (j, (x, norm))| {
                input.row(s + j, v);
                if v.iter().any(|v| !v.is_finite()) {
                    return Err(invalid("vectors must be finite".into()));
                }
                let scale = match metric {
                    Metric::L2 => 1.0,
                    Metric::Cosine => 1.0 / v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt().max(f64::MIN_POSITIVE),
                };
                let mut sum = 0f64;
                x.iter_mut().zip(v.iter()).for_each(|(o, &a)| {
                    let a = a as f64 * scale;
                    sum += a * a;
                    *o = a as f32;
                });
                *norm = sum as f32;
                Ok(())
            },
        )?;
        let (x32, xn) = (&x32[..b * d], &xn[..b]);
        let dots = &mut dots[..nq * b];
        times_transposed_f32(&q32, &x32, d, dots);
        near.par_iter_mut().enumerate().for_each(|(c, near)| {
            let (which, i) = (c / nq, c % nq);
            {
                let mut worst = if near.len() == m { near.iter().fold(f32::MIN, |w, a| w.max(a.0)) } else { f32::INFINITY };
                for (j, &dot) in dots[i * b..][..b].iter().enumerate() {
                    let (r, dist) = (s + j, xn[j] + qn[i] - 2.0 * dot);
                    if dist >= worst || r == queries[i] || (which == 1 && keep.unwrap()[r / 64] >> (r % 64) & 1 == 0) {
                        continue;
                    }
                    near.push((dist, r));
                    if near.len() > m {
                        let at = (0..near.len()).max_by(|&a, &c| near[a].0.total_cmp(&near[c].0)).unwrap();
                        near.swap_remove(at);
                    }
                    if near.len() == m {
                        worst = near.iter().fold(f32::MIN, |w, a| w.max(a.0));
                    }
                }
            }
        });
    }
    // Again in f64, from the rows themselves.
    let mut out: Vec<Vec<usize>> = Vec::with_capacity(lists * nq);
    for (c, near) in near.iter().enumerate() {
        let q = &q64[(c % nq) * d..][..d];
        block(input, near.iter().map(|a| a.1), metric, None, &mut v, &mut buf)?;
        let mut exact: Vec<(f64, usize)> = buf.chunks_exact(d).zip(near).map(|(x, a)| (x.iter().zip(q).map(|(x, q)| (x - q) * (x - q)).sum(), a.1)).collect();
        exact.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        out.push(exact.into_iter().take(k).map(|a| a.1).collect());
    }
    let kept = if lists == 2 { out.split_off(nq) } else { vec![Vec::new(); nq] };
    Ok((out, kept))
}

#[cfg(test)]
mod four_bit_tail_tests {
    use super::four_bit_tail;

    #[test]
    fn splits_the_last_two_levels() {
        // Cohere's 768 dimensions, cut by `rest` to 512 coordinates: the study's 128, 192, 192 of 8, 8, 4
        assert_eq!(four_bit_tail(&[128, 128, 256]), (vec![128, 192, 192], vec![8, 8, 4]));
        assert_eq!(four_bit_tail(&[128, 128, 256, 256]), (vec![128, 128, 256, 256], vec![8, 8, 8, 4]));
        assert_eq!(four_bit_tail(&[256, 256, 512]), (vec![256, 384, 384], vec![8, 8, 4]));
        // a block whose half is not a multiple of 32: the 4-bit level rounds down
        assert_eq!(four_bit_tail(&[16, 16, 32, 48]), (vec![16, 16, 48, 32], vec![8, 8, 8, 4]));
        // two levels, or a block under 64: all int8
        assert_eq!(four_bit_tail(&[128, 128]), (vec![128, 128], vec![8, 8]));
        assert_eq!(four_bit_tail(&[16, 16, 16]), (vec![16, 16, 16], vec![8, 8, 8]));
    }
}

#[cfg(test)]
mod nearest_tests {
    use super::nearest;

    /// The scan `nearest` stands for: in order, keeping a strictly smaller value.
    fn in_order(dots: &[f32], norms: &[f32]) -> u32 {
        let mut best = (f32::INFINITY, 0);
        for (i, (&dot, &n)) in dots.iter().zip(norms).enumerate() {
            if n - 2.0 * dot < best.0 {
                best = (n - 2.0 * dot, i as u32);
            }
        }
        best.1
    }

    #[test]
    fn finds_what_a_scan_in_order_finds() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for &len in if cfg!(miri) { &[0usize, 1, 16, 17, 33][..] } else { &[0, 1, 5, 15, 16, 17, 31, 32, 33, 100, 1000, 3001] } {
            for case in 0..if cfg!(miri) { 3 } else { 40 } {
                // few distinct values, so that ties are common; some infinities, NaNs and signed zeros
                let pick = |r: u64| match r % 23 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => -0.0,
                    3 => 0.0,
                    v => (v % 7) as f32 - 3.0,
                };
                let dots: Vec<f32> = (0..len).map(|_| pick(next())).collect();
                let norms: Vec<f32> = (0..len).map(|_| if case % 5 == 0 { f32::INFINITY } else { pick(next()) }).collect();
                assert_eq!(nearest(&dots, &norms), in_order(&dots, &norms), "len {len} case {case}");
            }
        }
    }
}

#[cfg(test)]
mod nearest_rows_tests {
    use super::*;

    #[test]
    fn the_pass_finds_what_a_scan_of_each_query_finds() {
        let (n, d) = if cfg!(miri) { (70, 9) } else { (3000, 40) };
        let mut s = 7u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        // clusters, and a few rows twice, so that there are near ties and exact ones
        let centres: Vec<f32> = (0..8 * d).map(|_| 4.0 * next()).collect();
        let mut x: Vec<f32> = (0..n * d).map(|i| centres[(i / d) % 8 * d + i % d] + next()).collect();
        for r in 0..if cfg!(miri) { 2 } else { 20 } {
            let (a, b) = (r * 37, r * 37 + 1);
            let row = x[a * d..][..d].to_vec();
            x[b * d..][..d].copy_from_slice(&row);
        }
        let rows = Slice { vectors: &x, d };
        let keep: Vec<u64> = (0..n.div_ceil(64)).map(|w| 0x9e37_79b9_7f4a_7c15u64.rotate_left(w as u32 * 7)).collect();
        let queries: Vec<usize> = (0..n).step_by(13).collect();
        for metric in [Metric::L2, Metric::Cosine] {
            let (all, kept) = nearest_rows(&rows, &queries, 10, metric, Some(&keep), None).unwrap();
            let unit = |r: usize| match metric {
                Metric::L2 => 1.0,
                Metric::Cosine => 1.0 / x[r * d..][..d].iter().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt(),
            };
            // (multiplied, not `powi`, whose last bit Rust leaves open and Miri draws at random: rows
            // given twice must tie)
            let dist = |a: usize, b: usize| -> f64 {
                (0..d).map(|i| x[a * d + i] as f64 * unit(a) - x[b * d + i] as f64 * unit(b)).map(|v| v * v).sum()
            };
            for (i, &q) in queries.iter().enumerate() {
                for (which, got) in [(0, &all[i]), (1, &kept[i])] {
                    let mut want: Vec<(f64, usize)> = (0..n).filter(|&r| r != q && (which == 0 || keep[r / 64] >> (r % 64) & 1 == 1)).map(|r| (dist(q, r), r)).collect();
                    want.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    let want: Vec<usize> = want.into_iter().take(10).map(|a| a.1).collect();
                    assert_eq!(got, &want, "{metric:?} query {q} kept {which}");
                }
            }
        }
        // no keep: the kept lists are empty
        let (all, kept) = nearest_rows(&rows, &queries[..3], 5, Metric::L2, None, None).unwrap();
        assert!(all.iter().all(|a| a.len() == 5) && kept.iter().all(|a| a.is_empty()));
    }
}

#[cfg(test)]
mod window_tests {
    use crate::{build, BuildOptions, Metric};

    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn a_window_builds_the_same_bytes() {
        let (n, d) = (6000, 48);
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let rows: Vec<f32> = (0..n * d)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / (1u64 << 23) as f32 - 1.0) + ((i / d) % 9) as f32 * 0.3
            })
            .collect();
        let ids: Vec<u64> = (0..n as u64).map(|i| i * 3 + 1).collect();
        for (metric, copies, records) in [(Metric::L2, 0.0, true), (Metric::Cosine, 0.2, true), (Metric::L2, 0.1, false)] {
            let mut o = BuildOptions::default();
            (o.metric, o.copies, o.records, o.lists) = (metric, copies, records, 40);
            let whole = build(&rows, d, &ids, &o).unwrap();
            // (n windows: one row each, so blocks of one row)
            for parts in [2, 3, 7, 1000, n] {
                o.window = whole.len() / parts + 1;
                assert!(build(&rows, d, &ids, &o).unwrap() == whole, "{metric:?} copies {copies} records {records}: {parts} windows");
            }
        }
    }
}
