//! Searching a segment.
//!
//! With a = query - mean and b = row - mean, |query - row|^2 = |a|^2 + |b|^2 - 2<a, b>, and |b|^2 is
//! stored. In the rotated space (A = basis a, B = basis b) the inner product splits by level:
//!     <A, B>  =  sum over levels of  <A_l, step * code_l>  +  <A_l, B_l - step * code_l>
//! The first term is an integer dot product once A_l * step is rounded to int8 weights w with scale
//! t, off by at most t/2 * sum|code|. (Where one coordinate dominates the weights, what that
//! rounding left is rounded again on its own grid: two integer dot products, off by at most the
//! largest of what is left after both, measured, times sum|code|; see `int8_weights`.) The
//! second is at most |A_l| * err (Cauchy-Schwarz; err is stored). Levels not read yet contribute
//! at most |A_rest| * rho (rho is stored). Finally |<a, b> - <A, B>| <= kappa |a| |b|, where
//! kappa = |I - basis' basis| was measured at build.
//! Every stored number is rounded the safe way, and `guard` covers the arithmetic of the scan:
//! - Each level adds four f32 products and sums of terms of about M = |a| bmax + bmax^2, each
//!   off by at most 2^-24 M (the rounding slack `half` * sum|code| can be larger than M when the
//!   steps differ widely between coordinates; its own f32 error is then a tiny share of the slack
//!   it adds, so the bound only loosens), and the int8 weights' scale is an f64 rounded to f32 (another 2^-24 M
//!   a level), so eight levels stay under 8 * 6 * 2^-24 M = 2.9e-6 M; the guard has 1e-5 M for it.
//!   A level read with two sets of weights has one product and one sum more (and its leftover is
//!   measured against the f32 scales, so no scale error): 8 * 8 * 2^-24 M = 3.8e-6 M at most.
//! - The query is rotated in f32 (`rotate`); `rotation_error` bounds what that does to A, and the
//!   guard has that times bmax.
//! - The last pass sums in f32 too (`dot_codes`); its bound (`sum_error`) is added row by row.
//!
//! With `tail` below 1 (`search_with`) the unread part is weighed at less than its worst case: the
//! rows returned still carry true bounds, but a row can be dismissed that a proof would keep.
//! Such a search also rotates with an f16 copy of the basis where the machine has a kernel for it
//! (`HalfBasis`, half the bytes to read), and counts what that rounding does to A the way it counts
//! what the codes got wrong: as independent roundings, at `HALF_DEVIATIONS` standard deviations in
//! the guard and in |a_out|, and in the variance `spread` reads. Its bounds then hold unless the
//! basis's roundings line up against the query by more than that: true bounds in all but name, not
//! a proof. A search that proves (`tail` 1, or all lists read, or `within`) uses the f32 basis.
//!
//! The bounds need |a| bmax and bmax^2 to be ordinary f32 numbers. `build` refuses data whose
//! spread is outside 1e-12..1e12, and a query too far away for that gets every row back unbounded.

use crate::build::FIRST_PIECES;
use crate::check;
use crate::{pack4, unpack4, Damage, Level, Metric, Segment, Sketch, NIBBLE};
use std::cell::Cell;
use std::collections::BinaryHeap;
use std::ops::Range;

#[cfg(target_arch = "x86_64")]
mod x86;

/// A row the search could not rule out, with bounds on its true squared distance (for `Cosine`,
/// between the unit-length vectors: 2 - 2 cos).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub id: u64,
    pub lower: f64,
    pub upper: f64,
}

/// How far the host's own arithmetic can be from the true squared distance. The search widens its
/// bounds by this, so they hold for the value the host will compute and the returned rows are a
/// superset of the top k by that value.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tolerance {
    /// The host's value is within this fraction of the true one.
    pub relative: f64,
    /// ... and within this much, in squared-distance units.
    pub absolute: f64,
}

/// How a search that need not prove weighs what it cannot know (`search_with`). An `f64` is a
/// `share` with the default `hedge`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tail {
    /// The share of the worst case at which the part of a row not yet read is weighed: 1 proves,
    /// less drops a row when it is that unlikely to be near enough (0.5 is the hosts' default).
    pub share: f64,
    /// Below a `share` of 1, the share of each final bound's half-width that counts at least: the
    /// rows handed back are those whose bounds, narrowed around their centre, overlap the k-th
    /// row's. More hands the host more rows to score and misses fewer neighbours (the default,
    /// `HEDGE`, is 0.4; 1 keeps every overlap). A row keeps more of its bounds when what its
    /// codes got wrong is likely to be a larger share of them (`SPREAD`). At a `share` of 1 it is
    /// not used.
    ///
    /// Both go toward 1 as a search reads more of the lists: by the cube of the share of the
    /// lists with rows it reads, of the way from what is asked to 1. A search of every list with
    /// rows proves, whatever it was asked; one of a tenth of them is within 0.001 of what was
    /// asked, one of half of them an eighth of the way to the proof.
    pub hedge: f64,
    /// Below a `share` of 1, whether the query may be rotated with the basis's f16 copy
    /// (`HalfBasis`) where the machine has a kernel for it: half the bytes to read, and memory
    /// that each process holds for a segment once it has searched it so (dp x d x 2 bytes: 17 MB
    /// at 3,072 dimensions, 0.8 MB at 768). `From<f64>` says yes. A search that proves ignores it.
    pub half_basis: bool,
    /// Whether the query may be rotated with the basis's int16 copy (`ShortBasis`) where the
    /// machine has a kernel for it and the f16 copy is not used: half the bytes of the f32 basis,
    /// with an error that is proved, so a search that proves may use it too. The copy is part of the
    /// segment (`BuildOptions::short_basis`), and a search reads it only in a process that trusts it
    /// (`Segment::trust_short_basis`, once its host has locked `short_basis_bytes` in memory):
    /// otherwise, and for a query 1e30 or more from the rows' mean, it uses the f32 basis, with no
    /// other sign. Off by default (`From<f64>` says no).
    pub short_basis: bool,
}

impl From<f64> for Tail {
    fn from(share: f64) -> Tail {
        Tail { share, hedge: HEDGE, half_basis: true, short_basis: false }
    }
}

impl Tail {
    /// NaN proves (a share of 1, the widest hedge) and anything else is held to 0..=1. A NaN would
    /// make every bound NaN and every row dismissed, a wrong answer with no error; above 1 only
    /// wastes reads.
    fn sane(self) -> Tail {
        let sane = |x: f64| if x.is_nan() { 1.0 } else { x.clamp(0.0, 1.0) };
        Tail { share: sane(self.share), hedge: sane(self.hedge), half_basis: self.half_basis, short_basis: self.short_basis }
    }
}

#[cfg(feature = "pages")]
thread_local! {
    static TOUCHED: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Notes that a search read these bytes, in builds with the `pages` feature (for counting the
/// pages a search touches); nothing otherwise.
#[inline(always)]
fn touch<T>(_bytes: &[T]) {
    #[cfg(feature = "pages")]
    TOUCHED.with(|t| t.borrow_mut().push((_bytes.as_ptr() as usize, size_of_val(_bytes))));
}

#[inline(always)]
fn touch_row(_l: &Level, _r: usize) {
    #[cfg(feature = "pages")]
    {
        touch(_l.row(_r));
        touch(std::slice::from_ref(_l.num(_r)));
    }
}

/// The (address, length) of everything searches on this thread read since the last call, in
/// builds with the `pages` feature.
#[cfg(feature = "pages")]
pub fn touched() -> Vec<(usize, usize)> {
    TOUCHED.with(|t| std::mem::take(&mut *t.borrow_mut()))
}

/// Rows swept in one go once the pruning bar is set: several lists, when lists are short.
const BATCH: usize = 512;

/// Where rows have sketches, a search with no bar yet first reads, of the first list, this many
/// times k of its rows (at least `FRONT_LEAST`), those its sketches allow most, to every level: the
/// list's front rows. The bar they set then rules out the rest of the list by its sketches, as it
/// does in the lists after it. Without this the first list's first level is read whole: in a
/// segment of records (`MAGIC_06`), the whole list, 160 pages of the 10M Cohere index's lists of
/// 790 rows when not in memory. (The share each round may let through, `SEED_PAST_SHARE`, does not
/// count the first list, as before.)
const FRONT_PER_K: usize = 2;
const FRONT_LEAST: usize = 16;

/// A search leans (`leaning`) the lists nearest the query, in `order`, until this many in a row
/// do not; and asks for this many centres ahead of the one it weighs.
const LEAN_QUIET: usize = 8;
/// The least cosine, past a level, of a list's centre with the query that leans the level's share
/// (and keeps the walk of `LEAN_QUIET` going). Below it the share rises by 0.08 at most (at 0.75,
/// to 0.83). On the review's 39 sets (examples/leaning), against leaning every list from any
/// positive cosine: no fewer rows found than f7d1000 on any; of the rows that found more, 153 of
/// 1,558,231 given up in the default lists and 422 of 1,512,569 in 2,000, but 34,980 of 862,410
/// in 40 lists, where k-means puts two clusters in a list and its centre leans by less (on
/// tight_d33, 1,193 of 2,000 neighbours at one list read against 1,304; f7d1000 340). Leaning
/// from any positive cosine cost 2 to 5 % more of the time of power_d384's queries, where it
/// changed no result (before d = 384 was left out altogether).
const LEAN_FROM: f64 = 0.35;
/// Rows that go on a level at a time to their end: how many rows ahead their deeper levels are asked for.
const ROW_AHEAD: usize = 16;
/// Under a sparse filter, how many of the rows it keeps are asked for ahead of the one scored.
const SPARSE_AHEAD: usize = 16;
/// A search under a sparse filter (`scan_kept`): the kept rows whose first level is checked as one
/// stream (a multiple of `SPARSE_AHEAD`), and the fewest rows that go on first.
const KEPT_CHUNK: usize = 256;
const KEPT_FIRST: usize = 32;
/// ... and how many of the rows ruled out at the first level, least promising first, it tries for
/// one ruled out with proof to close the result with, if no row did on the way.
const CLOSING_TRIES: usize = 16;
/// ... and how many buckets of their upper bounds the rows go on in, once the first `KEPT_FIRST`
/// (or 2 k) have set the bar: buckets, not a sort, as most of them outlast the first level.
const KEPT_BUCKETS: usize = 64;
/// A search of some lists under a sparse filter (`reads_every_kept`), in centres ranked (the
/// centres keep at most 128 coordinates, `KM_DIMS`, so this does not grow with the dimensions):
/// what it costs to read a kept row (its first level, and its share of the later levels), to find
/// and count the kept rows of a list it chooses, and to pass over a word of the filter's bits.
/// Measured on Cohere 1M (15,627 lists, x86 with VNNI) from the time of each path under filters
/// that keep one row in 10 to one in 10,000, at 1,024 to 4,096 lists: about 14 ns a centre, 50 a
/// row (26 at one row in 10, where the rows lie closer together; 64 at one in 1,000), 30 a list,
/// 1.5 a word. There, every kept row was read in 0.24 to 0.42 of the time at one row in 1,000 and
/// 10,000 (recall 1.0, from 0.37 to 0.97); at one in 100, in 1.06 to 1.59 of the time (recall 1.0,
/// from 0.93 to 0.995), and at one in 10, 2.2 to 4.8 times. So at one in 100 and 4,096 lists, the
/// closest, the lists are still read: every kept row is read where a filter keeps fewer than about
/// one row in 120 at 4,096 lists, one in 170 at 2,048 and one in 210 at 1,024.
const KEPT_ROW: f64 = 3.6;
const KEPT_LIST: f64 = 2.0;
const KEPT_WORD: f64 = 0.1;
/// A search of some lists under a filter that reads on past them (see `scan_checked`): how many
/// lists it ranks first.
const READ_ON_FIRST: usize = 64;
/// Rows of the basis a search with read checks checks and then rotates by at a time (`Guard::rotated`):
/// a multiple of 4, the rows a kernel takes at once. (16 rows of 768 floats: 48 KB.)
const ROTATE_PIECE: usize = 16;
/// A search of every list under a sparse filter ranks only the lists that hold a row it keeps; with
/// sums, which check the centres all at once, it ranks every centre instead (adding their sums as
/// it reads them) where at least one list in this many holds such a row.
const RANK_ALL: usize = 4;
/// First-level bytes past which a partial search asks for its next lists ahead of reading them.
// ponytail: one number for every machine (twice an M4's second-level cache); read the cache size if it matters.
const READ_AHEAD_FROM: usize = 32 << 20;
/// In a search that already drops rows without proof, the share of a row's final bounds' width
/// that still counts as overlap with the k-th row's, by default (`Tail::hedge`; a row can keep
/// more: `SPREAD`). On Cohere's 10M rows (300 queries, `tail` 0.5) the hedge is all that such a
/// search loses to a proof at the same lists. At 0.25 recall stalled short of the proof's 0.9890
/// / 0.9973 / 0.9990 at 512 / 1,024 / 2,048 lists, at 0.9773 / 0.9853 / 0.9870 (likely because
/// the more rows lie near the k-th, the more of them have bounds centred below their distance, and
/// those set the k-th narrowed top below some true neighbours' narrowed bounds). At 0.4 it is 0.9883 / 0.9967 / 0.9983, for 21 rows for the host to
/// score at 512 lists instead of 16 (25 at 0.5, which is the proof's recall) and no slower in
/// median. On the 1M rows any hedge from 0.25 finds what a proof does; 0.4 hands the host 14.5
/// rows for 10 instead of 13.0.
const HEDGE: f64 = 0.4;
/// In a search that already drops rows without proof, how many standard deviations of what a row's
/// codes got wrong its narrowed bounds keep at least, whatever the hedge (`scan`'s `spread`).
/// Measured on the rows a search finished, the truth lay within 1.9 of them of the bounds' centre
/// for 999 in 1,000 on 6,000 rows of rank 3 in 16 dimensions, and within 1.7 on rows with one
/// coordinate of 1,000 times the variance of the others (where nearly all of the error is in that
/// coordinate, and most rows are near one deviation one way or the other).
const SPREAD: f64 = 2.0;
/// In a search that already drops rows without proof and rotates with the f16 copy of the basis
/// (`HalfBasis`), how many standard deviations of what that rounding does to a row's <A, y> its
/// bounds take (in `guard`), and to |A| (in `out2`). `sigma` is set by the coarsest spacing of any
/// entry, where the typical rounding is a fifth of it (at 768 and 3,072 dimensions; at 1,536, a
/// thirteenth), so six of them are past 28 of a typical rounding: a bound missed by that is about
/// never. In the guard it is 1.1e-4 |a| bmax at 3,072 dimensions, against 6.6e-4 for f32's
/// rounding (2,720 rows); 4.2e-4 against 2.4e-4 at 1,536 (1,232 rows), 2.1e-4 against 0.9e-4 at
/// 768 (512 rows).
const HALF_DEVIATIONS: f64 = 6.0;
/// One list in this many of those a search reads goes first, nearest first, to set the bar.
const SEED_SHARE: usize = 8;
/// What a row is allowed for before it is dismissed on its sketch, per unit of `tail`. Two things
/// are unknown: what the sketch got wrong, with standard deviation sd = eps (the query's distance
/// from the list's centre), and the part of <A, B> past the sketch's coordinates, which for a row
/// near the query is not centred on zero: measured on Cohere's embeddings it is 0.19 +- 0.12 of
/// the most it can be, T = |A there| rho. A row is kept if its estimate plus
/// SKETCH_MEAN T + SKETCH_DEVIATIONS sqrt(sd^2 + (SKETCH_SPREAD T)^2) reaches the bar: at the
/// default tail of 0.5 that is two standard deviations of the two together. (With nothing past the
/// sketch it is two of the sketch's; with an exact sketch, 0.45 T, about the half of T the levels'
/// own rule allowed when this was measured; `levels_tail` has since raised the first level's to 0.75.
/// Measured on 100k rows at 64 / 256 / 512 lists: 2.5 deviations lose nothing and pass 871 /
/// 1,391 / 1,620 rows a query; 2 lose 2 neighbours in 10,000 and pass 596 / 848 / 939; 1.5 lose
/// 8 to 14 in 10,000 and pass 457 / 604 / 650.)
const SKETCH_DEVIATIONS: f64 = 4.0;
/// Whether this machine sweeps sketches of `dims` coordinates sixteen rows at a time: NEON, or
/// pshufb (SSSE3, x86-64-v2 and up; found when the program runs, so a baseline build has it too).
/// The kernels add a row's lookups, at most 254 for eight coordinates, in 16 bits.
fn sketch_kernel(dims: usize) -> bool {
    let fits = dims / 8 * 254 <= u16::MAX as usize;
    #[cfg(target_arch = "x86_64")]
    return fits && x86::isa() >= x86::Isa::Ssse3;
    #[cfg(not(target_arch = "x86_64"))]
    return fits && cfg!(target_arch = "aarch64");
}
const SKETCH_MEAN: f64 = 0.4;
/// In a search that guesses, about the most rows it reads past their sketches, as a share of the
/// rows it sweeps, per row asked for: of the nearest lists' (`SEED_PAST_SHARE`) and of the rest's. When
/// more pass, only the rows the sketch allows most are read. On Cohere's 10M rows (300 queries,
/// 256 lists) the median query passes 19% of the nearest lists' rows and 1.9% of the rest's, but a
/// tenth of them, whose neighbours are far, pass 72% and 39% or more: they read 133,000 rows past
/// their sketches against 8,600, and take four times as long. The rows a search found were among
/// the first 3,800 by what the sketch allows in 99 cases in 100 (512 lists). At k = 10 these are
/// 25% and 4.5%: at 64 to 2,048 lists they find every neighbour the search did without them, the
/// slowest tenth read 19,000 rows instead of 133,000, and 15% and 3% lost one in 3,000. The share
/// goes toward all of them as a search reads more of the lists, as `Tail` does (divided by 1 less
/// the cube of the share read), so a search of every list reads what it always did. A round may
/// let through `PAST_LEAST` rows per row asked for whatever its share: Cohere's 1M rows in lists
/// of 64 lost up to one neighbour in 1,000 at 32 to 128 lists with none (one in 3,000 with 20).
const SEED_PAST_SHARE: f64 = 0.025;
const PAST_SHARE: f64 = 0.0045;
const PAST_LEAST: f64 = 50.0;
/// The share holds only where the levels set apart most of the rows the sketches let through, so
/// that what the sketch allows a row says which of them could be near. Where the bounds are wide
/// for every row (heavy tails, rows of very different lengths, clusters of very different sizes
/// and spreads), nearly all of them go past every level and the host's scoring picks among them:
/// reading only those the sketch allows most then decides the result. On 200,000 rows of Student's
/// t with 1.5 degrees of freedom in 32 dimensions, recall at k = 10 fell from 0.995 to 0.950 at
/// 128 lists (and from 0.96 to 0.82 at k = 1 for queries three times as far out, falling as
/// lists were added); on 200,000 rows in clusters of very different sizes, from 0.933 to 0.903 at
/// 512 lists. So once more than `PAST_FINISHED` of the rows read past their sketches went past
/// every level, a search reads every row its sketches let through (`past_unranked`). That is
/// judged on no fewer rows than a round may let through whatever its share (`PAST_LEAST` per row
/// asked for): before then nothing is left out anyway, and the first rows, met while the bar is
/// still loose, go past every level far more often than the rest. On Cohere's 10M rows (1,000
/// queries, 16 to 2,048 lists) the most that ever went that far, judged from 50 rows on, is 45%
/// at k = 10, 46% at k = 40 and 65% at k = 100, where 29 queries in 1,000 gave up the share
/// though their levels set apart most of the rows, and together read up to 39% more rows past
/// their sketches (the same results but for one query at 64 lists); judged from `PAST_LEAST` per
/// row asked for on, it is 10%, 28%, 28% and 29% at k = 1, 10, 40 and 100. On Cohere's 1M rows
/// no search comes near it: at 16 to 1,024 lists the median share that went that far is 6% to
/// 12%, and the most a third. On the sets it guards the share stays above half well past that
/// many rows, and they find the same neighbours as when it was judged from 50.
const PAST_FINISHED: f64 = 0.5;
/// The share is per row asked for, but a search asked for fewer than `PAST_ASKED` rows reads as
/// many as one asked for that many: the sketch ranks a search's nearest row no better than its
/// tenth. (Per row, k = 1 found one in 100 fewer nearest rows at each of 32, 64 and 128 lists on
/// 200,000 rows in 40 tight clusters, where `PAST_FINISHED` does not come into it.)
const PAST_ASKED: usize = 10;
const SKETCH_SPREAD: f64 = 0.25;

/// Whether the levels set apart too few of the rows read past their sketches (`read`, of which
/// `finished` went past every level) for what the sketch allows them to choose which are read:
/// more than `PAST_FINISHED` went that far, of at least `least` (see there).
fn past_unranked(read: usize, finished: usize, least: f64) -> bool {
    read as f64 >= least && finished as f64 > PAST_FINISHED * read as f64
}

/// Rows added to a segment after it was built: encoded with the segment's own basis and steps
/// (`Segment::encode`), filed under its lists, and laid out as the segment lays out its own, so
/// a search reads them the same way and bounds them by the same proof.
///
/// An `Extra` owns its buffers (`new`) or borrows them from bytes the host maps (`from_bytes`), so
/// that processes can share one copy of it. Either way a search reads them the same way.
pub struct Extra {
    pub(crate) codes: Vec<Buf<i8>>,      // per level, rows x width, in list order
    pub(crate) meta: Vec<Buf<[f32; 4]>>, // per level, as `Level::meta`
    pub(crate) off: Buf<u64>,            // rows of list i are off[i]..off[i + 1]
    pub(crate) ids: Buf<u64>,
    pub(crate) bmax: f64,                // the largest |row - mean| among them
    order: Buf<u32>,                     // for each row as given, its place here
    given: Buf<u32>,                     // for each place here, the row as given
    /// Each row's sketch (`Encoded::sketch`), rows x (sketch bits / 8), and its four numbers; empty
    /// if the segment keeps no sketches. Read only when the rows are folded into a segment.
    pub(crate) sketch: Buf<u8>,
    pub(crate) sketch_numbers: Buf<[f32; 4]>,
    /// What of the segment the rows were encoded for their bytes record (`to_bytes`).
    shape: Shape,
    /// Made from bytes (`from_bytes`): their read checks, which a search checks what it reads
    /// against. None for rows gathered in memory (`new`), which need none.
    pub(crate) checks: Option<ExtraChecks>,
}

/// The read checks of an `Extra` made from bytes (`Extra::from_bytes`): a CRC-32C of each row's
/// unit at each level (its numbers and codes, and with the last level its id: `check::row_unit`),
/// row r's at level li at r * nl + li, borrowed from the bytes; and of each section read whole
/// (`EXTRA_SLOTS`), copied. A search checks each unit of the rows it reads before the unit's bytes
/// decide anything, as for a segment's own rows (`Guard`); a fold checks every one it copies.
pub(crate) struct ExtraChecks {
    units: &'static [u32],
    slots: [u64; EXTRA_SLOTS],
}

/// A buffer of an `Extra`: its own, or borrowed from mapped bytes (`Extra::from_bytes`). The
/// `'static` is not true of borrowed bytes: `from_bytes`'s caller keeps them for as long as the
/// `Extra` lives. So a borrowed slice is only ever read through the `Extra` (by deref), never
/// taken out of it.
pub(crate) type Buf<T> = std::borrow::Cow<'static, [T]>;

/// What an `Extra` keeps of the segment its rows were encoded for, to write in its bytes and to
/// check them against the segment `from_bytes` is given: the dimension, the metric, each level's
/// (lo, hi, bits) and the sketch bytes a row. (The lists are `off`'s.)
#[derive(Clone, Debug, PartialEq)]
struct Shape {
    d: usize,
    metric: Metric,
    levels: Vec<[usize; 3]>,
    sketch: usize,
}

impl Shape {
    fn of(seg: &Segment) -> Shape {
        Shape { d: seg.d, metric: seg.metric, levels: seg.levels.iter().map(|l| [l.lo, l.hi, l.bits]).collect(), sketch: seg.sketch_bytes() }
    }

    /// Bytes of the header (`Extra::to_bytes`).
    fn head(&self) -> usize {
        8 * (EXTRA_FIXED + 4 * self.levels.len())
    }
}

/// An `Extra`'s bytes (`Extra::to_bytes`) start with this word, then `EXTRA_VERSION`.
const EXTRA_MAGIC: u64 = u64::from_le_bytes(*b"PROVEXT1");
const EXTRA_VERSION: u64 = 1;
/// Header words before the levels' four each.
const EXTRA_FIXED: usize = 9;
/// The read checks' slots: a CRC-32C (in the low 32 bits of a u64) of each section read whole.
const SLOT_HEAD: usize = 0;
const SLOT_OFF: usize = 1;
const SLOT_IDS: usize = 2;
const SLOT_ORDER: usize = 3;
const SLOT_GIVEN: usize = 4;
pub(crate) const SLOT_SKETCH: usize = 5;
pub(crate) const SLOT_SKETCH_NUMBERS: usize = 6;
const EXTRA_SLOTS: usize = 7;
/// The sections the slots check, by name (`Damage::AddedSection`).
const EXTRA_SLOT_NAMES: [&str; EXTRA_SLOTS] = ["header", "offsets", "ids", "order", "given", "sketches", "sketches' numbers"];

/// Bytes of codes a row at a level of (lo, hi, bits), as `Level::bytes`.
fn level_bytes([lo, hi, bits]: [usize; 3]) -> usize {
    (hi - lo) * bits / 8
}

/// `n` rounded up to 8.
fn pad8(n: usize) -> Option<usize> {
    Some(n.checked_add(7)? & !7)
}

/// The sizes in bytes of an `Extra`'s sections in order, before padding (`Extra::to_bytes`):
/// offsets, ids, order, given, each level's numbers, each level's codes, sketches and their
/// numbers, the rows' read checks and the sections'. `None` if they do not fit in a `usize`.
fn extra_sections(rows: usize, lists: usize, shape: &Shape) -> Option<Vec<usize>> {
    let mut s = vec![lists.checked_add(1)?.checked_mul(8)?, rows.checked_mul(8)?, rows.checked_mul(4)?, rows.checked_mul(4)?];
    for _ in &shape.levels {
        s.push(rows.checked_mul(16)?);
    }
    for &l in &shape.levels {
        s.push(rows.checked_mul(level_bytes(l))?);
    }
    s.push(rows.checked_mul(shape.sketch)?);
    s.push(if shape.sketch > 0 { rows.checked_mul(16)? } else { 0 });
    s.push(rows.checked_mul(shape.levels.len())?.checked_mul(4)?);
    s.push(8 * EXTRA_SLOTS);
    Some(s)
}

/// The whole length of an `Extra`'s bytes: the header, each section padded to 8, the checksum.
fn extra_len(head: usize, sections: &[usize]) -> Option<usize> {
    sections.iter().try_fold(head, |at, &s| at.checked_add(pad8(s)?))?.checked_add(8)
}

/// Writes bytes to `out` a section at a time, and adds them up as it goes: a CRC-32C of them all
/// (`crc`), and of the section being written if it has a read check of its own (`part`)
/// (`Extra::write_to`).
struct Sink<'w, W: std::io::Write> {
    out: &'w mut W,
    crc: u32,
    part: Option<u32>,
    len: usize,
}

impl<W: std::io::Write> Sink<'_, W> {
    fn put(&mut self, b: &[u8]) -> std::io::Result<()> {
        self.crc = check::update(self.crc, b);
        if let Some(part) = &mut self.part {
            *part = check::update(*part, b);
        }
        self.len += b.len();
        self.out.write_all(b)
    }

    /// `v`, numbers of `word` bytes, little-endian.
    fn numbers<T>(&mut self, v: &[T], word: usize) -> std::io::Result<()> {
        let b = crate::build::bytes_of(v);
        if cfg!(target_endian = "little") || word == 1 {
            return self.put(b);
        }
        let mut buf = [0u8; 4096]; // (a multiple of every word)
        for piece in b.chunks(buf.len()) {
            let t = &mut buf[..piece.len()];
            t.copy_from_slice(piece);
            t.chunks_exact_mut(word).for_each(|w| w.reverse());
            self.put(t)?;
        }
        Ok(())
    }

    /// Ends a section with zeros to a multiple of 8 bytes; its CRC-32C (of its bytes before
    /// them), if it was begun by `section`.
    fn end(&mut self) -> std::io::Result<u64> {
        let crc = self.part.take().map_or(0, |part| !part);
        self.put(&[0u8; 8][..self.len.next_multiple_of(8) - self.len])?;
        Ok(crc as u64)
    }

    /// A section of `v` with a read check of its own (`numbers`, `end`): its CRC-32C.
    fn section<T>(&mut self, v: &[T], word: usize) -> std::io::Result<u64> {
        self.part = Some(!0);
        self.numbers(v, word)?;
        self.end()
    }

    /// A section of `v` without one (the rows' numbers and codes, checked a row at a time).
    fn plain<T>(&mut self, v: &[T], word: usize) -> std::io::Result<()> {
        self.numbers(v, word)?;
        self.end().map(|_| ())
    }
}

/// `b` as `T`s (plain numbers, any bits a valid value), for as long as the caller says.
///
/// # Safety
/// `b` starts at an address aligned for `T` and holds a whole number of them, and stays unchanged
/// and mapped for as long as the slice returned is used.
unsafe fn view<T>(b: &[u8]) -> &'static [T] {
    debug_assert!(b.as_ptr() as usize % align_of::<T>() == 0 && b.len() % size_of::<T>() == 0);
    // SAFETY: the caller's.
    unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<T>(), b.len() / size_of::<T>()) }
}

/// One row as `Segment::encode` returns it: what the host stores for a row added after the build.
#[derive(Clone, Debug, PartialEq)]
pub struct Encoded {
    /// The list the row is filed under.
    pub list: u32,
    /// |row - mean|, rounded up.
    pub norm: f32,
    /// A code for every coded rotated coordinate, one a byte whatever its level's bits (-7..=7 in a
    /// level of 4 bits).
    pub codes: Vec<i8>,
    /// Per level (sum of |code|, error norm, tail norm), then |row - mean|^2 / 2.
    pub numbers: Vec<f32>,
    /// The row's sketch as the build makes them (a sign bit per sketched coordinate, then its four
    /// numbers), so that a fold can give the row one; empty bits if the segment keeps none.
    pub sketch: Vec<u8>,
    pub sketch_numbers: [f32; 4],
}

/// An added row as the host hands it to `Extra::new`: the parts of an `Encoded`, and its id.
pub struct Added<'r> {
    pub id: u64,
    pub list: u32,
    pub norm: f32,
    pub codes: &'r [i8],
    pub numbers: &'r [f32],
    pub sketch: &'r [u8],
    pub sketch_numbers: [f32; 4],
}

impl Extra {
    /// Gathers `rows` added rows of `seg`, row i being `row(i)`, as `Segment::encode` gave them.
    pub fn new<'r>(seg: &Segment, rows: usize, row: impl Fn(usize) -> Added<'r>) -> Extra {
        let (lists, nl, sk) = (seg.lists(), seg.levels.len(), seg.sketch.as_ref().map_or(0, |s| s.dims / 8));
        let mut off = vec![0u64; lists + 1];
        (0..rows).for_each(|i| off[row(i).list as usize + 1] += 1);
        (0..lists).for_each(|l| off[l + 1] += off[l]);
        let mut next = off.clone();
        let (mut ids, mut order, mut bmax) = (vec![0u64; rows], vec![0u32; rows], 0f64);
        let mut codes: Vec<Vec<i8>> = seg.levels.iter().map(|l| vec![0i8; rows * l.bytes()]).collect();
        let mut meta: Vec<Vec<[f32; 4]>> = (0..nl).map(|_| vec![[0f32; 4]; rows]).collect();
        let (mut sketch, mut sketch_numbers) = (vec![0u8; rows * sk], vec![[0f32; 4]; if sk > 0 { rows } else { 0 }]);
        for i in 0..rows {
            let a = row(i);
            assert!(a.codes.len() == seg.levels[nl - 1].hi && a.numbers.len() == 3 * nl + 1 && a.sketch.len() == sk && (a.list as usize) < lists, "a row encoded by this segment");
            let p = next[a.list as usize] as usize;
            next[a.list as usize] += 1;
            (ids[p], order[i], bmax) = (a.id, p as u32, bmax.max(a.norm as f64));
            for (li, l) in seg.levels.iter().enumerate() {
                let (row, from) = (&mut codes[li][p * l.bytes()..][..l.bytes()], &a.codes[l.lo..l.hi]);
                if l.bits == 4 {
                    assert!(from.iter().all(|&c| (-7..=7).contains(&c)), "a row encoded by this segment (codes of a 4-bit level within 7)");
                    // SAFETY: i8 and u8 have one layout.
                    pack4(from, unsafe { &mut *(row as *mut [i8] as *mut [u8]) });
                } else {
                    row.copy_from_slice(from);
                }
                meta[li][p] = [a.numbers[3 * li], a.numbers[3 * li + 1], a.numbers[3 * li + 2], a.numbers[3 * nl]];
            }
            if sk > 0 {
                sketch[p * sk..][..sk].copy_from_slice(a.sketch);
                sketch_numbers[p] = a.sketch_numbers;
            }
        }
        let mut given = vec![0u32; rows];
        order.iter().enumerate().for_each(|(i, &p)| given[p as usize] = i as u32);
        Extra {
            codes: codes.into_iter().map(Buf::Owned).collect(),
            meta: meta.into_iter().map(Buf::Owned).collect(),
            off: Buf::Owned(off),
            ids: Buf::Owned(ids),
            bmax,
            order: Buf::Owned(order),
            given: Buf::Owned(given),
            sketch: Buf::Owned(sketch),
            sketch_numbers: Buf::Owned(sketch_numbers),
            shape: Shape::of(seg),
            checks: None,
        }
    }

    pub fn rows(&self) -> usize {
        self.ids.len()
    }

    /// For each row as it was given to `new`, its place among the added rows: the order a search's
    /// bits for them are in.
    pub fn order(&self) -> &[u32] {
        &self.order
    }

    /// The rows' ids, by place (in list order).
    pub fn ids(&self) -> &[u64] {
        &self.ids
    }

    /// For a place among the added rows, the row as it was given to `new`.
    pub fn given(&self, place: usize) -> usize {
        self.given[place] as usize
    }

    /// The added rows' levels, as wide as `seg`'s. The kernels read a row's codes by the segment's
    /// widths, so rows encoded for another segment (another dimension or other widths) are refused
    /// here: their codes would be read past their end.
    pub(crate) fn levels<'a>(&'a self, seg: &Segment) -> Vec<Level<'a>> {
        assert!(self.codes.len() == seg.levels.len() && self.meta.len() == seg.levels.len(), "added rows of this segment: a level each");
        seg.levels
            .iter()
            .zip(&self.codes)
            .zip(&self.meta)
            .map(|((l, codes), meta)| {
                let level = Level::dense(l.lo, l.hi, l.bits, codes, meta);
                assert!(meta.len() == self.ids.len() && codes.len() == meta.len() * level.bytes(), "added rows of this segment: its widths");
                level
            })
            .collect()
    }

    /// The length of `to_bytes`.
    pub fn byte_len(&self) -> usize {
        let sections = extra_sections(self.rows(), self.off.len() - 1, &self.shape).expect("an Extra's sections fit in memory");
        extra_len(self.shape.head(), &sections).expect("an Extra's sections fit in memory")
    }

    /// The rows as bytes that `from_bytes` reads back, borrowing them where they lie: `byte_len`
    /// of them. A host writes them to a file once and every process maps it.
    ///
    /// The layout, little-endian throughout. A header of u64 words:
    /// - 0: the magic `PROVEXT1` (its 8 bytes as they read); 1: the format version, 1;
    /// - 2: rows; 3: lists; 4: the segment's dimension; 5: its metric (0 L2, 1 cosine);
    /// - 6: levels (nl); 7: sketch bytes a row (0 if the segment keeps no sketches);
    /// - 8: bmax, the largest |row - mean| of the rows (an f64's bits);
    /// - then four words a level: its lo, hi and bits as the segment has them, and its bytes of
    ///   codes a row (`(hi - lo) * bits / 8`: two codes a byte at 4 bits).
    ///
    /// Then the sections, each starting at a multiple of 8 bytes (from the start, so at an address
    /// aligned to 8 where the bytes start at one), padded with zeros to a multiple of 8:
    /// - the lists' offsets, lists + 1 u64 (rows of list i are at places off[i]..off[i + 1]);
    /// - the ids, rows u64, by place;
    /// - order, rows u32 (each row as given to `new`, its place); given, rows u32 (the inverse);
    /// - each level's numbers in turn, rows [f32; 4] (a row's sum of |code|, error norm and tail
    ///   norm at the level, then |row - mean|^2 / 2, as `Encoded::numbers` gives them);
    /// - each level's codes in turn, rows x its bytes a row (i8; packed at 4 bits as the segment
    ///   packs them);
    /// - the sketches, rows x sketch bytes (u8); their numbers, rows [f32; 4] (none without sketches);
    /// - the rows' read checks, rows x nl u32: row r's at level li at r * nl + li, the CRC-32C of
    ///   its numbers, then its codes, then (at the last level) its id, as they lie above (the unit
    ///   a segment's read checks give a row at a level);
    /// - the sections' read checks, 7 u64, each a CRC-32C in its low 32 bits (the high 32 are 0):
    ///   of the header, the offsets, the ids, order, given, the sketches and their numbers, each
    ///   section's bytes without its padding.
    ///
    /// Last, a u64: the CRC-32C of every byte before it, in its low 32 bits; the high 32 are 0.
    /// (Every CRC-32C here is the one the segments' read checks compute: `check::crc`.)
    ///
    /// Rows read from bytes are written with the read checks they came with, so that damage to
    /// them is still found in the copy.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_len());
        self.write_to(&mut out).expect("a Vec takes every byte");
        out
    }

    /// Writes the bytes `to_bytes` returns to `out`, a section at a time, without making them all
    /// first: a host can write a large `Extra` to a file without a second copy of it in memory.
    /// (The rows' read checks are made as they are written, a few thousand rows at a time.)
    pub fn write_to(&self, out: &mut impl std::io::Write) -> std::io::Result<()> {
        let mut sink = Sink { out, crc: !0, part: None, len: 0 };
        let mut head = vec![EXTRA_MAGIC, EXTRA_VERSION, self.rows() as u64, (self.off.len() - 1) as u64, self.shape.d as u64, self.shape.metric as u64];
        head.extend([self.shape.levels.len() as u64, self.shape.sketch as u64, self.bmax.to_bits()]);
        head.extend(self.shape.levels.iter().flat_map(|&l| [l[0], l[1], l[2], level_bytes(l)].map(|x| x as u64)));
        let mut slots = [0u64; EXTRA_SLOTS];
        slots[SLOT_HEAD] = sink.section(&head, 8)?;
        slots[SLOT_OFF] = sink.section(&self.off, 8)?;
        slots[SLOT_IDS] = sink.section(&self.ids, 8)?;
        slots[SLOT_ORDER] = sink.section(&self.order, 4)?;
        slots[SLOT_GIVEN] = sink.section(&self.given, 4)?;
        for meta in &self.meta {
            sink.plain(meta, 4)?;
        }
        for codes in &self.codes {
            sink.plain(codes, 1)?;
        }
        slots[SLOT_SKETCH] = sink.section(&self.sketch, 1)?;
        slots[SLOT_SKETCH_NUMBERS] = sink.section(&self.sketch_numbers, 4)?;
        match &self.checks {
            Some(c) => {
                sink.plain(c.units, 4)?;
                slots = c.slots;
            }
            None => {
                let levels = self.own_levels();
                let nl = levels.len();
                let mut units: Vec<u32> = Vec::with_capacity(4096 * nl);
                for r in 0..self.rows() {
                    units.extend(levels.iter().enumerate().map(|(li, l)| check::row_unit(l, r, (li + 1 == nl).then(|| &self.ids[r]))));
                    if units.len() >= 4096 * nl {
                        sink.numbers(&units, 4)?;
                        units.clear();
                    }
                }
                sink.numbers(&units, 4)?;
                sink.end()?;
            }
        }
        sink.section(&slots, 8)?;
        let (crc, len) = (!sink.crc, sink.len);
        debug_assert_eq!(len + 8, self.byte_len());
        sink.out.write_all(&(crc as u64).to_le_bytes())
    }

    /// The rows' levels, as wide as those of the segment they were encoded for.
    fn own_levels(&self) -> Vec<Level<'_>> {
        self.shape.levels.iter().zip(&self.codes).zip(&self.meta).map(|((&[lo, hi, bits], codes), meta)| Level::dense(lo, hi, bits, codes, meta)).collect()
    }

    /// Added rows that borrow their buffers from `bytes`, as `to_bytes` wrote them, without
    /// copying: what a host does with a file of them that it maps. `seg` is the segment the rows
    /// were encoded for.
    ///
    /// Reads the header, the offsets, `order` and `given` whole, and checks them against their
    /// checksums; and with `check_sum`, every byte against the checksum at the end. Searches
    /// (`Segment::search_also`, `within_also`) then check each unit of the rows they read, as they
    /// read it, against the rows' read checks (and the offsets whole, once a search; the ids whole
    /// where a search returns every row), as a segment's searches check its rows: on a mismatch
    /// they return no rows and name the unit (`Scratch::damage`, `Damage::Added`,
    /// `Damage::AddedSection`). A fold checks every row it copies, and the sketches. So without
    /// `check_sum`, bytes damaged where no search or fold reads them go unnoticed until one does.
    ///
    /// An error, never a panic or a read past the end, when: the bytes do not start at an address
    /// aligned to 8; the magic or the version is not this format's; their length is not the one
    /// their header gives; the header does not match `seg` (its lists, dimension, metric, levels
    /// with each one's lo, hi, bits and bytes a row, and sketch bytes a row); bmax is not a finite
    /// number at least 0; the offsets do not rise from 0 to rows; `order` and `given` are not
    /// inverse permutations of 0..rows; padding is not zero; the header, the offsets, `order` or
    /// `given` do not match their checksums; or, with `check_sum`, the checksum at the end does
    /// not match. On a big-endian machine, always an error.
    ///
    /// # Safety
    /// `bytes` must stay mapped and unchanged for as long as the `Extra` returned lives (a host
    /// keeps the map beside it, and drops the `Extra` first).
    pub unsafe fn from_bytes(seg: &Segment, bytes: &[u8], check_sum: bool) -> Result<Extra, String> {
        fn no<T>(what: impl std::fmt::Display) -> Result<T, String> {
            Err(format!("calipers added rows: {what}"))
        }
        if cfg!(target_endian = "big") {
            return no("their bytes are little-endian, and are borrowed only on a little-endian machine");
        }
        if bytes.as_ptr() as usize % 8 != 0 {
            return no("their bytes must start at an address aligned to 8");
        }
        let len = bytes.len();
        let word_at = |b: &[u8], i: usize| b.get(8 * i..).and_then(|b| b.get(..8)).and_then(|w| <[u8; 8]>::try_from(w).ok()).map(u64::from_le_bytes);
        let word = |i: usize| -> Result<u64, String> {
            match word_at(bytes, i) {
                Some(w) => Ok(w),
                None => no(format!("{len} bytes, fewer than their header")),
            }
        };
        if word(0)? != EXTRA_MAGIC {
            return no("not the bytes of added rows (Extra::to_bytes)");
        }
        if word(1)? != EXTRA_VERSION {
            return no(format!("format version {}, where this reader reads {EXTRA_VERSION}", word(1)?));
        }
        let shape = Shape::of(seg);
        let (rows, lists, nl) = (word(2)?, word(3)?, shape.levels.len());
        let mut wrong = Vec::new();
        for (what, has, wants) in [("lists", lists, seg.lists() as u64), ("dimensions", word(4)?, shape.d as u64), ("metric", word(5)?, shape.metric as u64), ("levels", word(6)?, nl as u64), ("sketch bytes a row", word(7)?, shape.sketch as u64)] {
            if has != wants {
                wrong.push(format!("{what} {has}, where the segment has {wants}"));
            }
        }
        if wrong.is_empty() {
            for (i, &l) in shape.levels.iter().enumerate() {
                for (j, (what, wants)) in [("lo", l[0]), ("hi", l[1]), ("bits", l[2]), ("bytes a row", level_bytes(l))].into_iter().enumerate() {
                    let has = word(EXTRA_FIXED + 4 * i + j)?;
                    if has != wants as u64 {
                        wrong.push(format!("level {i}'s {what} {has}, where the segment's is {wants}"));
                    }
                }
            }
        }
        if !wrong.is_empty() {
            return no(format!("made for another segment: {}", wrong.join(", ")));
        }
        let bmax = f64::from_bits(word(8)?);
        if !(bmax.is_finite() && bmax >= 0.0) {
            return no(format!("bmax {bmax}, not a finite number at least 0"));
        }
        // (`order` and `given` name places in u32)
        let Some(rows) = usize::try_from(rows).ok().filter(|&r| r <= u32::MAX as usize) else {
            return no(format!("{rows} rows, more than places a u32 names"));
        };
        let lists = lists as usize; // (the segment's)
        let Some((sections, want)) = extra_sections(rows, lists, &shape).and_then(|s| extra_len(shape.head(), &s).map(|l| (s, l))) else {
            return no(format!("{rows} rows, more than fit in memory"));
        };
        if len != want {
            return no(format!("{len} bytes, where their header gives {want}"));
        }
        if check_sum {
            let stored = word(len / 8 - 1)?;
            if stored != check::crc(&[&bytes[..len - 8]]) as u64 {
                return no("their bytes do not match their checksum");
            }
        }
        let mut parts: Vec<&[u8]> = Vec::with_capacity(sections.len());
        let mut at = shape.head();
        for &size in &sections {
            let end = at + size; // (within `want`: no overflow)
            let next = end.next_multiple_of(8);
            match (bytes.get(at..end), bytes.get(end..next)) {
                (Some(part), Some(pad)) if pad.iter().all(|&b| b == 0) => parts.push(part),
                (Some(_), Some(_)) => return no(format!("padding at byte {end} is not zero")),
                _ => return no(format!("{len} bytes, where their header gives {want}")),
            }
            at = next;
        }
        let slots: [u64; EXTRA_SLOTS] = std::array::from_fn(|i| word_at(parts[7 + 2 * nl], i).unwrap_or(0));
        // (the sections read whole here: checked whole here)
        for (slot, part) in [(SLOT_HEAD, &bytes[..shape.head()]), (SLOT_OFF, parts[0]), (SLOT_ORDER, parts[2]), (SLOT_GIVEN, parts[3])] {
            if check::crc(&[part]) as u64 != slots[slot] {
                return no(format!("their {} do not match their checksum", EXTRA_SLOT_NAMES[slot]));
            }
        }
        // SAFETY (each view): every section starts at a multiple of 8 from bytes that start at an
        // address aligned to 8 (both checked), is a whole number of its numbers (its size is
        // `extra_sections`'s), and stays unchanged and mapped while the `Extra` lives (the caller's).
        let (off, order, given): (&'static [u64], &'static [u32], &'static [u32]) = unsafe { (view(parts[0]), view(parts[2]), view(parts[3])) };
        if off[0] != 0 || off[lists] != rows as u64 || off.windows(2).any(|w| w[0] > w[1]) {
            return no(format!("the lists' offsets do not rise from 0 to {rows}"));
        }
        if !order.iter().enumerate().all(|(i, &p)| given.get(p as usize) == Some(&(i as u32))) {
            return no("order and given are not inverse permutations of the rows");
        }
        // SAFETY: as above.
        unsafe {
            Ok(Extra {
                meta: (0..nl).map(|i| Buf::Borrowed(view(parts[4 + i]))).collect(),
                codes: (0..nl).map(|i| Buf::Borrowed(view(parts[4 + nl + i]))).collect(),
                off: Buf::Borrowed(off),
                ids: Buf::Borrowed(view(parts[1])),
                bmax,
                order: Buf::Borrowed(order),
                given: Buf::Borrowed(given),
                sketch: Buf::Borrowed(view(parts[4 + 2 * nl])),
                sketch_numbers: Buf::Borrowed(view(parts[5 + 2 * nl])),
                shape,
                checks: Some(ExtraChecks { units: view(parts[6 + 2 * nl]), slots }),
            })
        }
    }

    /// Checks section `slot` of rows read from bytes (`from_bytes`) against its stored checksum,
    /// if they were: `Damage::AddedSection` (with `also`, the rows' place among the rows given)
    /// if it does not match.
    pub(crate) fn check_section(&self, slot: usize, also: usize) -> Result<(), Damage> {
        let Some(c) = &self.checks else { return Ok(()) };
        let b = match slot {
            SLOT_OFF => check::bytes(&self.off),
            SLOT_IDS => check::bytes(&self.ids),
            SLOT_SKETCH => check::bytes(&self.sketch),
            SLOT_SKETCH_NUMBERS => check::bytes(&self.sketch_numbers),
            _ => unreachable!("a section read after from_bytes"),
        };
        if check::crc(&[b]) as u64 == c.slots[slot] { Ok(()) } else { Err(Damage::AddedSection { also, section: EXTRA_SLOT_NAMES[slot] }) }
    }

    /// Checks row r at level li of rows read from bytes against its read check, if they were
    /// (`levels` theirs: `levels`): `Damage::Added` if it does not match.
    #[inline]
    pub(crate) fn check_row(&self, levels: &[Level], li: usize, r: usize, also: usize) -> Result<(), Damage> {
        let Some(c) = &self.checks else { return Ok(()) };
        let nl = levels.len();
        let unit = check::row_unit(&levels[li], r, (li + 1 == nl).then(|| &self.ids[r]));
        if c.units[r * nl + li] == unit { Ok(()) } else { Err(Damage::Added { also, row: r, level: li }) }
    }
}

/// Buffers a search reuses, and counts of what the searches did with them.
#[derive(Default)]
pub struct Scratch {
    /// Rows whose first level was read, rows that outlasted it, and rows that outlasted every level,
    /// summed over the searches made with these buffers.
    pub swept: u64,
    pub outlasted: u64,
    pub finished: u64,
    /// Rows whose sketch did not dismiss them (they were then read as `swept` counts every row).
    pub passed: u64,
    past: Vec<usize>, // rows of a batch that passed their sketch
    seen: Vec<i32>,   // past the nearest lists, the most the sketch allows each row it did not dismiss (as `key` makes it)
    alive: Vec<(f32, usize, f32)>, // (bound, row, certain part)
    reach: Vec<f32>,                // per list, how near its centre is
    keys: Vec<i32>,
    rows: Vec<usize>,  // under a sparse filter, the rows it keeps of each list read, list after list
    picked: Vec<usize>, // ... the i-th list's being rows[picked[i]..picked[i + 1]]
    held: Vec<usize>,   // ... in a search of every list, those rows in the order they are stored
    holders: Vec<(usize, usize)>, // ... and the lists that hold them, each with where its rows start in `held`
    kept: Vec<(f32, f32, u32, u32)>, // ... (`scan_kept`) each row's (ub, known) after its first level, the row and its store
    seq: Vec<(f32, f32, u32, u32)>,  // ... and those rows in the order they go on
    asked: Vec<bool>,                // ... (under a filter) the lists asked for, as the search reads on past them
    rest: Vec<(f32, usize)>,         // ... and the lists past them
    /// The lists a search reads, as (how near, list) (`scan_checked`). Kept here, not made anew:
    /// it grows to every list (250 KB at 15,627 lists), and a buffer that size made and freed by
    /// each search was given back to the system and faulted in again, page by page, in each search
    /// (35 page faults a search on Cohere 1M under a filter of 1 in 100, 6% of its time).
    order: Vec<(f32, usize)>,
    /// If set, a search hands it each row of the segment (or a copy) it is about to read past the
    /// row's first level, a level at a time (the row's codes, then its numbers), all of a list's
    /// rows in doubt before it reads the first of them; never rows added since (`Extra`), which
    /// the host holds. These lie scattered through the segment. A host whose segment is a map of
    /// a file that may not all be in memory can ask the system for them at once
    /// (`madvise(MADV_WILLNEED)`), so that the reads go to the disk together rather than one page
    /// fault at a time. (Each is a system call: a host whose segment is in memory leaves it unset.
    /// The lists' first levels and sketches are read in runs, which the system reads ahead by
    /// itself; asking for them too gained nothing.)
    pub advise: Option<fn(&[u8])>,
    /// The lists the last search's answer depends on, if it read some of them (`lists_used`).
    used: Vec<u32>,
    used_some: bool,
    /// Whether the last search, of some lists under a sparse filter, read every kept row (`read_every_kept`).
    every_kept: bool,
    /// Bytes the searches made with these buffers checked against their stored checksums (in a
    /// segment with read checks), summed as `swept` is.
    pub checked: u64,
    /// What the last search found damaged (`damage`).
    damage: Option<Damage>,
}

impl Scratch {
    /// The lists whose rows the answer of the last search made with these buffers depends on, if it
    /// read some lists and was given no filter (`include` None) or one that keeps at least one of
    /// the segment's rows in eight: the lists it read (the nearest `probes` that hold rows, and
    /// under a filter those it read on to, nearest first, until they held their share of the kept
    /// rows), and the lists it passed over because they held no row, built or added (`also`). Under
    /// such a filter, which lists it reads on to depends on the segment's rows and the filter's
    /// bits for them alone (rows added since are not counted), so rows added later change it only
    /// as they change a search with no filter. A host that drops some built rows from every search
    /// by a filter (rows deleted since the build, say) keeps these lists. `None` if it read every
    /// list, was given a sparse filter (which reads rows, not lists, or every list), searched within
    /// a radius, or ruled on rows without reading lists (a query too far out for bounds).
    ///
    /// A list that holds no row is ranked past every other, so a row added to one can move it
    /// among the nearest; and how many lists hold rows sets the share read, which moves `tail`
    /// toward 1. Rows elsewhere count only through the largest |row - mean| of the rows it read
    /// (`Segment::bmax` for the segment's, and every added row's), which every bound owes
    /// something to. So a row added to a list not named here, and no farther from the mean than
    /// `Segment::bmax`, changes nothing it returns. A host whose transactions must be serializable
    /// can lock these lists (and, for every such search, rows added farther out than
    /// `Model::bmax`, the least `Segment::bmax` of its segments) in place of the whole index.
    pub fn lists_used(&self) -> Option<&[u32]> {
        self.used_some.then_some(&self.used[..])
    }

    /// Whether the last search made with these buffers, of some lists under a sparse filter, read
    /// every row the filter keeps instead of the kept rows of the lists it would have read: where
    /// that is less work (`Segment::search_with`). It returned what a search of that many lists
    /// returns (with tail 1, what a search of every list does), from every kept row; asked for more
    /// lists, it reads the same rows.
    pub fn read_every_kept(&self) -> bool {
        self.every_kept
    }

    /// Bytes the last search made with these buffers read that do not match their stored checksum
    /// (a segment with read checks, `Segment::checked`, or rows added since read from bytes,
    /// `Extra::from_bytes`), if any: the first unit it found so. That
    /// search returned no rows (an empty list, which a search that finds nothing wrong never
    /// returns for k above 0 over a segment with rows): its answer must not be used, and the host
    /// should raise an error and make the segment again.
    pub fn damage(&self) -> Option<Damage> {
        self.damage
    }

    /// The bytes its buffers hold (their capacity). A host can keep one `Scratch` from search to
    /// search, so that no search makes and frees the buffers (a buffer that size, freed, goes back
    /// to the system and is faulted in again page by page); with this it can drop one that a large
    /// search left large. What a search returns does not depend on what the buffers held before.
    pub fn bytes(&self) -> usize {
        fn b<T>(v: &Vec<T>) -> usize {
            v.capacity() * std::mem::size_of::<T>()
        }
        b(&self.past) + b(&self.seen) + b(&self.alive) + b(&self.reach) + b(&self.keys) + b(&self.rows) + b(&self.picked) + b(&self.held)
            + b(&self.holders) + b(&self.kept) + b(&self.seq) + b(&self.asked) + b(&self.rest) + b(&self.order) + b(&self.used)
    }
}

/// A search's read checks (`check`): each unit is checked where the search reads it, before its
/// bytes decide anything. The first that fails is kept, and the search stops and returns nothing.
/// The segment's rows (store 0) and copies (1) by the segment's checks; the rows added since
/// (store 2 + e, `also[e]`) by their own, where they were read from bytes (`Extra::from_bytes`),
/// as CRC-32Cs a row at a time; rows gathered in memory are not checked.
struct Guard<'s, 'a> {
    seg: &'s Segment<'a>,
    checks: Option<&'s check::Checks<'a>>,
    also: &'s [(&'s Extra, Option<&'s [u64]>)],
    /// Bytes checked.
    bytes: Cell<u64>,
    damage: Cell<Option<Damage>>,
}

impl<'s, 'a> Guard<'s, 'a> {
    fn new(seg: &'s Segment<'a>, also: &'s [(&'s Extra, Option<&'s [u64]>)]) -> Self {
        Guard { seg, checks: seg.checks.as_ref(), also, bytes: Cell::new(0), damage: Cell::new(None) }
    }

    /// The rows added since of store `s` (2 on), if they have read checks.
    #[inline(always)]
    fn added(&self, s: usize) -> Option<&'s Extra> {
        self.also.get(s.wrapping_sub(2)).map(|a| a.0).filter(|e| e.checks.is_some())
    }

    /// A section of the rows added since read whole (`Extra::check_section`): of every batch with
    /// read checks.
    fn added_section(&self, slot: usize) -> bool {
        self.also.iter().enumerate().all(|(e, (extra, _))| {
            if extra.checks.is_some() {
                self.count(match slot { SLOT_OFF => size_of_val(&extra.off[..]), _ => size_of_val(&extra.ids[..]) });
            }
            extra.check_section(slot, e).map_or_else(|d| self.fail(d), |()| true)
        })
    }

    #[inline(always)]
    fn ok(&self) -> bool {
        self.damage.get().is_none()
    }

    #[cold]
    #[inline(never)]
    fn fail(&self, damage: Damage) -> bool {
        if self.ok() {
            self.damage.set(Some(damage));
        }
        false
    }

    #[inline(always)]
    fn count(&self, bytes: usize) {
        self.bytes.set(self.bytes.get() + bytes as u64);
    }

    /// A section read whole (`check`'s slots).
    fn small(&self, slot: usize) -> bool {
        let Some(c) = self.checks else { return true };
        if c.sums() && (slot == check::CENT_CODES || slot == check::CENT_META) {
            // (the centres' sums, A and B, in these two slots)
            if slot == check::CENT_META {
                return true;
            }
            let cent = &self.seg.cent;
            self.count(size_of_val(cent.codes) + size_of_val(cent.meta));
            return self.centres(&check::centres(self.seg));
        }
        let b = self.seg.slot_bytes(slot);
        self.count(b.len());
        check::crc(&[b]) as u64 == c.small[slot] || self.fail(Damage::Section(check::SLOT_NAMES[slot]))
    }

    /// The query rotated by the basis (`rotate`), the basis checked (`check::BASIS`) as it is read:
    /// `ROTATE_PIECE` rows at a time, each piece's CRC taken and the piece then rotated while it is
    /// in cache, so the basis (2.4 MB at 768 dimensions, more than a core's second-level cache) is
    /// read from memory once, not once to check and again to rotate. A row's coordinate is its own
    /// (the same, bit for bit, in pieces), and none is used unless the whole basis matches.
    /// Where this process checked the basis once and its pages cannot change (`trust_basis`), it is
    /// read with no check.
    fn rotated(&self, a: &[f32]) -> Option<Vec<f64>> {
        let basis = self.seg.basis;
        let Some(c) = self.checks.filter(|_| !self.seg.basis_trusted()) else { return Some(rotate(basis, a)) };
        let (mut out, mut reg) = (Vec::with_capacity(basis.len() / a.len().max(1)), !0u32);
        for piece in basis.chunks(ROTATE_PIECE * a.len().max(1)) {
            reg = check::update(reg, check::bytes(piece));
            out.extend(rotate(piece, a));
        }
        self.count(size_of_val(basis));
        (!reg as u64 == c.small[check::BASIS] || self.fail(Damage::Section(check::SLOT_NAMES[check::BASIS]))).then_some(out)
    }

    /// A list's offsets (its rows', its copies' and its sketch blocks').
    #[inline]
    fn dir(&self, list: usize) -> bool {
        let Some(c) = self.checks else { return true };
        self.count(48);
        check::dir_unit(self.seg, list) == c.dir(list) || self.fail(Damage::List { list, sketches: false })
    }

    /// A list's sketch blocks.
    #[inline]
    fn sketch(&self, list: usize) -> bool {
        let Some(c) = self.checks else { return true };
        let b = check::sketch_bytes(self.seg, list);
        self.count(b.len());
        let ok = match c.stored {
            check::Stored::Crc { lists, .. } => check::crc(&[b]) == lists[list][1],
            check::Stored::Sums { lists, .. } => check::sketch_sums(self.seg, list) == check::Sums { a: lists[list][check::LIST_SKETCH], b: lists[list][check::LIST_SKETCH + 1] },
        };
        ok || self.fail(Damage::List { list, sketches: true })
    }

    /// The sketch blocks of `lists`, read one list after another: with sums, as one stream
    /// (`check::blocks`) against the lists' stored sums moved to where each list's blocks stand
    /// in it; one list at a time (`sketch`) with CRCs, or to say which list if they do not match.
    fn sketches<I: Iterator<Item = usize> + Clone>(&self, lists: I) -> bool {
        let Some(c) = self.checks else { return true };
        let (check::Stored::Sums { lists: stored, .. }, Some(sk)) = (c.stored, &self.seg.sketch) else {
            return lists.into_iter().all(|list| self.sketch(list));
        };
        let size = sk.block_bytes();
        let (mut want, mut at) = (check::Sums::default(), 0i64);
        for list in lists.clone() {
            want.join(check::Sums { a: stored[list][check::LIST_SKETCH], b: stored[list][check::LIST_SKETCH + 1] }.shifted(at - sk.off[list] as i64));
            at += (sk.off[list + 1] - sk.off[list]) as i64;
        }
        let mut got = check::Sums::default();
        check::blocks(&mut got, 0, size, lists.clone().map(|list| check::sketch_bytes(self.seg, list)));
        if got == want {
            self.count(at as usize * size);
            return true;
        }
        lists.into_iter().all(|list| self.sketch(list))
    }

    /// Row r of store `s` (0 the segment's rows, 1 their copies, 2 on the rows added since) at
    /// level `li`: its numbers and codes, and at the last level its id.
    #[inline]
    fn row(&self, s: usize, levels: &[Level], ids: &[u64], li: usize, r: usize) -> bool {
        if s >= 2 {
            return self.added_row(s, levels, li, r);
        }
        let Some(c) = self.checks.filter(|_| s < 2) else { return true };
        let (nl, l) = (levels.len(), &levels[li]);
        let last = li + 1 == nl;
        self.count(16 + l.bytes() + 8 * last as usize);
        check::row_sum(c.sums(), l, r, last.then(|| &ids[r])) == c.row(s, nl, li, r) || self.fail(Damage::Row { row: r, level: li, copy: s == 1 })
    }

    /// `row` for rows added since (store s, 2 on).
    #[inline]
    fn added_row(&self, s: usize, levels: &[Level], li: usize, r: usize) -> bool {
        let Some(extra) = self.added(s) else { return true };
        self.count(16 + levels[li].bytes() + 8 * (li + 1 == levels.len()) as usize);
        extra.check_row(levels, li, r, s - 2).map_or_else(|d| self.fail(d), |()| true)
    }

    /// Whether the segment's rows and centres have sums (`check::Sums`), which kernels add up as
    /// they read.
    #[inline(always)]
    fn sums(&self) -> bool {
        self.checks.is_some_and(|c| c.sums())
    }

    /// Sums to add store `s`'s rows to as they are read, if it has them.
    #[inline(always)]
    fn lanes(&self, s: usize) -> Option<check::Sums> {
        (self.sums() && s < 2).then(check::Sums::default)
    }

    /// The centres, by their sums added up as they were ranked (or after).
    fn centres(&self, sums: &check::Sums) -> bool {
        let Some(c) = self.checks else { return true };
        let cent = &self.seg.cent;
        self.count(size_of_val(cent.codes) + size_of_val(cent.meta));
        *sums == check::Sums { a: c.small[check::CENT_CODES], b: c.small[check::CENT_META] } || self.fail(Damage::Section(check::SLOT_NAMES[check::CENT_CODES]))
    }

    /// The rows of `lists` of store `s` (offsets `off`) at the first level (not the last), by their
    /// sums added up as they were read, one list after another (`lanes`, a stream: `check::stream`),
    /// against the lists' stored sums (`check::Checks::first`) moved to where each list's rows
    /// stand in the stream; one by one only if they do not match (`rows`, those of the lists), to
    /// say which.
    fn summed<I: Iterator<Item = usize> + Clone>(&self, s: usize, levels: &[Level], off: &[u64], lists: impl Iterator<Item = usize>, rows: I, sums: &check::Sums) -> bool {
        let Some(c) = self.checks.filter(|_| s < 2) else { return true };
        debug_assert!(c.sums() && levels.len() > 1);
        let (nl, l) = (levels.len(), &levels[0]);
        let (mut want, mut at) = (check::Sums::default(), 0i64);
        for list in lists {
            want.join(c.first(s, list).shifted(at - off[list] as i64));
            at += (off[list + 1] - off[list]) as i64;
        }
        self.count(at as usize * (16 + l.bytes()));
        *sums == want || {
            let bad = rows.clone().find(|&r| check::row_sum(true, l, r, None) != c.row(s, nl, 0, r));
            self.fail(Damage::Row { row: bad.unwrap_or_else(|| rows.clone().next().unwrap_or(0)), level: 0, copy: s == 1 })
        }
    }

    /// `row` for several rows. With sums, as one group (`check::group`, the k-th row given unit k)
    /// against their stored sums added up the same way; one by one only if they do not match.
    #[inline]
    fn rows<I: Iterator<Item = usize> + Clone>(&self, s: usize, levels: &[Level], ids: &[u64], li: usize, rows: impl IntoIterator<IntoIter = I>) -> bool {
        let mut rows = rows.into_iter();
        if s >= 2 {
            return self.added(s).is_none() || rows.all(|r| self.added_row(s, levels, li, r));
        }
        let Some(c) = self.checks.filter(|c| s < 2 && c.sums()) else {
            return rows.into_iter().all(|r| self.row(s, levels, ids, li, r));
        };
        let (nl, l) = (levels.len(), &levels[li]);
        let last = li + 1 == nl;
        let (mut want, mut count) = (check::Sums::default(), 0usize);
        for (k, r) in rows.clone().enumerate() {
            want.add(k, c.row(s, nl, li, r));
            count += 1;
        }
        if count < 2 {
            return rows.into_iter().all(|r| self.row(s, levels, ids, li, r));
        }
        self.count(count * (16 + l.bytes() + 8 * last as usize));
        let mut got = check::Sums::default();
        check::stream(&mut got, rows.clone(), |r| check::row_spans(l, r, last.then(|| &ids[r])));
        got == want || rows.into_iter().all(|r| self.row(s, levels, ids, li, r))
    }

    /// Rows of store `s` at level `li` (not the last), by their sums added up as they were read
    /// (`lanes`, a stream: the k-th of `rows` unit k), against their stored sums added up the same
    /// way; one by one only if they do not match, to say which.
    fn read_rows<I: Iterator<Item = usize> + Clone>(&self, s: usize, levels: &[Level], li: usize, rows: I, sums: &check::Sums) -> bool {
        let Some(c) = self.checks.filter(|_| s < 2) else { return true };
        debug_assert!(c.sums() && li + 1 < levels.len());
        let (nl, l) = (levels.len(), &levels[li]);
        let (mut want, mut count) = (check::Sums::default(), 0usize);
        for (k, r) in rows.clone().enumerate() {
            want.add(k, c.row(s, nl, li, r));
            count += 1;
        }
        self.count(count * (16 + l.bytes()));
        *sums == want || {
            let bad = rows.clone().find(|&r| check::row_sum(true, l, r, None) != c.row(s, nl, li, r));
            self.fail(Damage::Row { row: bad.unwrap_or_else(|| rows.clone().next().unwrap_or(0)), level: li, copy: s == 1 })
        }
    }

    /// Asks for row r's stored checksum at level `li` (of store `s`), to be read soon.
    #[inline(always)]
    fn prefetch(&self, s: usize, nl: usize, li: usize, r: usize) {
        if s >= 2 {
            if let Some(c) = self.added(s).and_then(|e| e.checks.as_ref()) {
                prefetch_bytes(c.units.as_ptr().wrapping_add(r * nl + li).cast());
            }
        } else if let Some(c) = self.checks {
            prefetch_bytes(c.row_at(s, nl, li, r));
        }
    }
}

/// What a query needs per level: int8 weights and the multipliers of the row's numbers.
#[derive(Clone)]
struct QLevel {
    w: Vec<i8>,
    scale: f32, // times the integer dot product
    /// A second set of int8 weights for what rounding `w` left over, or none: a level whose weights
    /// one coordinate dominates rounds all the others coarsely on its grid (`int8_weights`).
    fine: Vec<i8>,
    fine_scale: f32, // times the integer dot product with `fine`
    bias: i32,       // `NIBBLE` sum(w), for a level of 4 bits (`dot4`)
    fine_bias: i32,  // ... and of `fine`
    half: f32,  // times the row's l1: what rounding the weights can add
    norm: f32,  // |A[lo..hi]|, times the row's err
    rest: f32,  // |A[hi..]| (times `levels_tail`), times the row's rho
    proof: f32, // |A[hi..]| itself: what the row's rho is weighed at when a dismissal has to be a proof
    precise: f64, // what `dot_codes` can be off by on this level, as a share of sum |c w|
}

/// What a row's final bounds are made of (`Bounder::of`): the query's unrounded weights, its
/// levels, what the bounds owe to arithmetic (`guard`), the largest |row - mean| read, |a_out|^2,
/// |a|^2 and the host's tolerance.
struct Bounder<'q> {
    weights32: &'q [f32],
    ql: &'q [QLevel],
    guard: f64,
    bmax: f64,
    out2: f64,
    an2: f64,
    tol: Tolerance,
}

impl Bounder<'_> {
    /// A row's bounds from every level, with unrounded weights: (lower, upper) on its squared distance.
    #[inline]
    fn of(&self, levels: &[Level], r: usize) -> (f64, f64) {
        let (an2, bmax, tol) = (self.an2, self.bmax, self.tol);
        let (mut est, mut slack) = (0f64, self.guard);
        let mut sums = [0f32; crate::MAX_LEVELS];
        level_sums(levels, r, self.weights32, &mut sums);
        for ((l, q), sum) in levels.iter().zip(self.ql).zip(sums) {
            let err = l.num(r)[1] as f64;
            est += sum as f64;
            // the code's error, and the f32 sum's: a share of sum |c w| <= |A_level| |decoded| <= |A_level| (bmax + err)
            slack += q.norm as f64 * (err + q.precise * (bmax + err));
        }
        // what no level codes: at most |a_out| times the last level's rho, which is |b_out|
        slack += self.out2.sqrt() * levels[levels.len() - 1].num(r)[2] as f64;
        let half = levels[0].num(r)[3];
        // (`half` was rounded down from the nearest f32, so two steps up is above the true value.)
        (
            ((an2 + 2.0 * half as f64 - 2.0 * (est + slack)) * (1.0 - tol.relative) - tol.absolute).max(0.0),
            (an2 + 2.0 * half.next_up().next_up() as f64 - 2.0 * (est - slack)) * (1.0 + tol.relative) + tol.absolute,
        )
    }

    /// What a row's (upper bound on <A, B>) - |b|^2/2 must reach not to be dropped, with `limit`
    /// the k-th upper bound found so far (a distance must clear it by the tolerance).
    #[inline]
    fn bar_at(&self, limit: f64) -> f32 {
        ((self.an2 - (limit + self.tol.absolute) / (1.0 - self.tol.relative)) / 2.0 - self.guard) as f32
    }
}

/// What a search that need not prove narrows a found row's bounds to (`Narrow::spread`): what its
/// codes got wrong, per level (`noise`), the hedge, and the f16 basis's part (`basis_var`).
struct Narrow<'q> {
    noise: &'q [f64],
    hedge: f64,
    basis_var: f64,
}

impl Narrow<'_> {
    /// The share of a row's bounds kept: the hedge, or `SPREAD` standard deviations of what its
    /// codes got wrong, if that is more (see `scan_checked`).
    #[inline]
    fn spread(&self, levels: &[Level], r: usize, lower: f64, upper: f64) -> f64 {
        let var: f64 = levels.iter().zip(self.noise).map(|(l, f)| f * (l.num(r)[1] as f64).powi(2)).sum::<f64>() + self.basis_var * 2.0 * levels[0].num(r)[3] as f64;
        let half = (upper - lower) / 4.0; // the bounds' half-width on <A, B>
        if half > 0.0 { self.hedge.max((SPREAD * var.sqrt() / half).min(1.0)) } else { self.hedge }
    }
}

/// A level whose largest weight is more than this many times the mean size of its others is read
/// with two sets of int8 weights (`int8_weights`): one set would leave the others fewer than four
/// of its 127 steps on average. Measured, the first level of Cohere's embeddings at 10M rows is at
/// 168 to 575 (300 queries) and its other levels at 9 at most; at 1M rows every level is at 27 at
/// most, so those are read as before.
const TWO_TERMS_FROM: f64 = 32.0;

/// What a level weighs a row's unread part at, in a search that weighs it at `tail` (and its
/// sketch at `tail` too). The first level: halfway from there to the proof's 1, so 0.75 at the
/// default 0.5. Once its rounding is small (two sets of weights), the unread part is most of what
/// a row's bound leaves open after one level, and it needs the larger share: measured on Cohere's
/// 10M rows (300 queries), 0.5 loses 0.23% of the neighbours at 512 and 2,048 lists (recall 0.9773
/// to 0.9750, 0.9870 to 0.9847) and 0.75 none (0.6 loses one in 3,000). The levels after it read
/// what the first left open and need no more than `tail`: there the same neighbours are found with
/// 0.5 as with 0.75, at 16 to 2,048 lists on the 10M rows and 16 to 1,024 on the 1M (both list
/// counts), and the rows read past the second level fall from 21,937 to 4,868 a query at 512
/// lists on the 10M rows (0.4 loses one neighbour in 3,000).
fn levels_tail(tail: f64, level: usize) -> f64 {
    if tail < 1.0 && level == 0 { (1.0 + tail) / 2.0 } else { tail }
}

/// What a level weighs the unread part of the rows of one list at, in a search that weighs it at
/// `share` (`levels_tail`) for a row it knows nothing more of, when the list's centre has
/// coordinates past the level and the query's unread part points along the centre's there by
/// `along` (the cosine of the two). The share assumes the unread part of a row points anywhere;
/// a row is its list's centre and its own offset from it, and there the centre's part is known:
/// <A, B> past the level is <A, C> + <A, B - C>. Weighing only the offset at `share`, with the
/// offset at right angles to the centre (as it is on average: the centre is the rows' mean), a
/// row of length rho past the level, of which the centre is c, reaches
///     along |A| c + share |A| sqrt(rho^2 - c^2),
/// and over every rho at least c that is at most sqrt(along^2 + share^2) |A| rho: the share this
/// returns (1 at most, the proof's; `share` where the centre points away or has nothing there).
///
/// In tight clusters the unread parts of a query and of its neighbours are nearly their cluster's
/// centre's, and point the same way (on 20,000 rows in 40 clusters of 32 dimensions, the part past
/// the first level of every true neighbour of 50 queries lay within 0.0009 of the query's own
/// direction): there the unread part is at its worst case, the share undercounts it by
/// (1 - share) |A| rho, about 26 where the 10th neighbour is 0.09 away in squared distance, and
/// rows were dismissed for it at any number of lists short of all of them, whatever the hedge.
/// A search leans only where the centres keep every coordinate the rows are coded in (128 or
/// fewer); with more (Cohere's 768 dimensions, or 384 of them coded) it is f7d1000's search.
fn leaning(share: f64, along: f64) -> f64 {
    if along > 0.0 { (along * along + share * share).sqrt().min(1.0) } else { share }
}

/// A level's weights (A_l times the steps) as int8: (w, scale, fine, fine scale, half), so that
/// <weights, code> is scale <w, code> + fine scale <fine, code>, give or take half sum |code|.
///
/// One set of weights is rounded on a grid of (largest weight) / 127, which is off by half a step
/// of that grid at most. When one coordinate dominates (Cohere's first principal component at
/// 10M rows: seven times the second), that grid is coarse for all the others and the rounding is
/// most of what the level leaves unknown. Then what the first rounding left is rounded again, on
/// its own grid, and `half` is the largest of what is left after both, measured: about 1/254 of
/// the first grid's half step at most, for a second dot product a row.
fn int8_weights(w: &[f64]) -> (Vec<i8>, f32, Vec<i8>, f32, f32) {
    let up = |x: f64| (x as f32).next_up();
    let big = w.iter().fold(0f64, |m, x| m.max(x.abs()));
    let t = (big / 127.0).max(1e-300);
    let coarse: Vec<i8> = w.iter().map(|x| (x / t).round() as i8).collect();
    let one = |coarse| (coarse, t as f32, Vec::new(), 0.0, up(t / 2.0));
    // the mean size of the others
    let others = (w.iter().map(|x| x.abs()).sum::<f64>() - big) / (w.len().max(2) - 1) as f64;
    if big <= TWO_TERMS_FROM * others {
        return one(coarse);
    }
    // What the first weights leave, against the scale the scan multiplies by (an f32), exactly
    // but for the f64 rounding of each difference (2^-53 of at most `big`).
    let scale = t as f32;
    let left: Vec<f64> = w.iter().zip(&coarse).map(|(x, &c)| x - scale as f64 * c as f64).collect();
    let fine_scale = (left.iter().fold(0f64, |m, x| m.max(x.abs())) / 127.0) as f32;
    if !fine_scale.is_normal() {
        return one(coarse); // nothing left to round (or too little for an f32 scale)
    }
    // (|x| / fine_scale stays below 127.5, so no fine weight is -128)
    let fine: Vec<i8> = left.iter().map(|x| (x / fine_scale as f64).round() as i8).collect();
    let rest = left.iter().zip(&fine).fold(0f64, |m, (x, &f)| m.max((x - fine_scale as f64 * f as f64).abs()));
    (coarse, scale, fine, fine_scale, up(rest + 4.0 * f64::EPSILON * big))
}

/// What a query needs to read rows' sketches (`build::sketch`): kappa <A, s> + base, plus the
/// allowance (see SKETCH_DEVIATIONS), with the rows' numbers left in their 16-bit units and the
/// units folded in here.
struct QSketch {
    /// Per four coordinates, <A, s> over them for each of the sixteen sign patterns, shifted to
    /// start at zero and scaled so the largest table ends at 127.
    tables: Vec<[u8; 16]>,
    lift: f32, // kappa <A, s> = (raw kappa) (lift (sum of table entries) - drop)
    drop: f32,
    base: f32,
    eps: f32,   // times a row's eps and the query's distance from the list's centre: the deviations allowed of the sketch's error
    mid: f32,   // times a row's rho: where the part past the sketch is centred
    wide: f32,  // times a row's rho: the deviations allowed of that part
    head2: f32, // |A|^2 over the sketch's coordinates
}

/// The sketches of one list, a row at a time: `keep(row, ub)` for each row of `rows` (the list's, in
/// blocks from `s.off[list]`) that its sketch does not put below `cut`, where `ub + reach` is the
/// most the sketch allows the row (what is compared with `cut`). `reach` is the list's
/// <A, centre> - |centre|^2 / 2. What `sketch_sweep` must equal; it is the kernel on machines
/// without one written by hand.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn sketch_sweep_plain(s: &Sketch, list: usize, rows: Range<usize>, q: &QSketch, reach: f32, cut: f32, keep: &mut impl FnMut(usize, f32)) {
    let (vecs, away) = (s.dims / 8, (q.head2 - 2.0 * reach).max(0.0).sqrt());
    for (i, r) in rows.enumerate() {
        let block = &s.blocks[(s.off[list] as usize + i / 16) * s.block_bytes()..][..s.block_bytes()];
        let sum: u32 = (0..vecs).map(|v| (q.tables[2 * v][(block[16 * v + i % 16] & 15) as usize] + q.tables[2 * v + 1][(block[16 * v + i % 16] >> 4) as usize]) as u32).sum();
        let number = |k: usize| u16::from_ne_bytes([block[16 * vecs + 32 * k + 2 * (i % 16)], block[16 * vecs + 32 * k + 2 * (i % 16) + 1]]);
        let (x, y) = (number(2) as f32 * (q.eps * away), number(3) as f32 * q.wide);
        let ub = fma(fma(number(0) as f32 * fma(-q.drop, sum as f32, q.lift), number(1) as i16 as f32, q.base), number(3) as f32, q.mid) + fma(x * x, y, y).sqrt();
        if ub >= cut - reach {
            keep(r, ub);
        }
    }
}

/// An integer that sorts as the float does (`unkey` undoes it): selecting among bare integers is
/// fast.
fn key(x: f32) -> i32 {
    (x.to_bits() as i32) ^ (((x.to_bits() as i32) >> 31) & 0x7fff_ffff)
}

fn unkey(k: i32) -> f32 {
    f32::from_bits((k ^ ((k >> 31) & 0x7fff_ffff)) as u32)
}

/// The `rank`-th largest of `keys` (the largest is the first; `rank` is 1..=keys.len()), with
/// the `rank` largest moved to the front.
fn nth_largest(keys: &mut [i32], rank: usize) -> f32 {
    unkey(*keys.select_nth_unstable_by(rank - 1, |a, b| b.cmp(a)).1)
}

/// The bar of a round of lists past the nearest (`scan`): `most` at the `rank`-th of what the
/// sketches allow the rows seen, and `guard` at the 4 `rank`-th, below which no row is kept.
/// (Rows dropped level with `guard` do not change either bar to come: as many as 4 `rank` are
/// kept above it.)
fn round_check(seen: &mut Vec<i32>, rank: usize, most: &mut f32, guard: &mut f32) {
    if seen.len() > 4 * rank {
        *guard = nth_largest(seen, 4 * rank);
        seen.truncate(4 * rank);
    }
    *most = if seen.len() > rank { nth_largest(seen, rank) } else { *guard };
}

/// `sketch_sweep_plain`, sixteen rows at a time where written by hand: a block's bytes are looked
/// up in the query's tables a register of sixteen rows at a time (a nibble indexes a table of
/// sixteen), the sums are carried in 16 bits, and the rows' four numbers and one comparison are
/// done four rows at a time. A row costs about twenty instructions and 32 bytes.
fn sketch_sweep(s: &Sketch, list: usize, rows: Range<usize>, q: &QSketch, reach: f32, cut: f32, keep: &mut impl FnMut(usize, f32)) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let (vecs, bytes) = (s.dims / 8, s.block_bytes());
        let blocks = s.off[list] as usize..s.off[list + 1] as usize;
        assert!(q.tables.len() == 2 * vecs && blocks.end * bytes <= s.blocks.len() && rows.len() <= 16 * blocks.len());
        let away = (q.head2 - 2.0 * reach).max(0.0).sqrt();
        // SAFETY: every block read is inside `s.blocks` (asserted), 16 vecs bytes of bits and 128 of numbers each;
        // the numbers are u16 at an even offset of a block that starts on an even address (`parse` checks it).
        unsafe {
            let (lift, drop, base, eps, mid, wide, cuts) = (vdupq_n_f32(q.lift), vdupq_n_f32(-q.drop), vdupq_n_f32(q.base), vdupq_n_f32(q.eps * away), vdupq_n_f32(q.mid), vdupq_n_f32(q.wide), vdupq_n_f32(cut - reach));
            let (low, tables) = (vdupq_n_u8(15), q.tables.as_ptr().cast::<u8>()); // 2 vecs tables of sixteen bytes (asserted)
            for (i, b) in blocks.enumerate() {
                let block = s.blocks.as_ptr().add(b * bytes);
                // (four running sums a half: one would make every addition wait for the one before)
                let look = |v: usize| {
                    let x = vld1q_u8(block.add(16 * v));
                    vaddq_u8(vqtbl1q_u8(vld1q_u8(tables.add(32 * v)), vandq_u8(x, low)), vqtbl1q_u8(vld1q_u8(tables.add(32 * v + 16)), vshrq_n_u8(x, 4)))
                };
                let (mut lo, mut hi) = ([vdupq_n_u16(0); 4], [vdupq_n_u16(0); 4]);
                let mut v = 0;
                while v + 4 <= vecs {
                    let t = [look(v), look(v + 1), look(v + 2), look(v + 3)];
                    for c in 0..4 {
                        lo[c] = vaddw_u8(lo[c], vget_low_u8(t[c]));
                        hi[c] = vaddw_high_u8(hi[c], t[c]);
                    }
                    v += 4;
                }
                while v < vecs {
                    let t = look(v);
                    lo[0] = vaddw_u8(lo[0], vget_low_u8(t));
                    hi[0] = vaddw_high_u8(hi[0], t);
                    v += 1;
                }
                let (lo, hi) = (vaddq_u16(vaddq_u16(lo[0], lo[1]), vaddq_u16(lo[2], lo[3])), vaddq_u16(vaddq_u16(hi[0], hi[1]), vaddq_u16(hi[2], hi[3])));
                let numbers = block.add(16 * vecs).cast::<u16>();
                for (g, sums) in [vget_low_u16(lo), vget_high_u16(lo), vget_low_u16(hi), vget_high_u16(hi)].into_iter().enumerate() {
                    let number = |k: usize| vcvtq_f32_u32(vmovl_u16(vld1_u16(numbers.add(16 * k + 4 * g))));
                    let signed = vcvtq_f32_s32(vmovl_s16(vld1_s16(numbers.add(16 + 4 * g).cast())));
                    let (x, rho) = (vmulq_f32(number(2), eps), number(3));
                    let y = vmulq_f32(rho, wide);
                    let known = vfmaq_f32(vfmaq_f32(vmulq_f32(number(0), vfmaq_f32(drop, vcvtq_f32_u32(vmovl_u16(sums)), lift)), signed, base), rho, mid);
                    let ub = vaddq_f32(known, vsqrtq_f32(vfmaq_f32(vmulq_f32(x, x), y, y)));
                    let pass = vcgeq_f32(ub, cuts);
                    if vmaxvq_u32(pass) != 0 {
                        let (mut m, mut u) = ([0u32; 4], [0f32; 4]);
                        vst1q_u32(m.as_mut_ptr(), pass);
                        vst1q_f32(u.as_mut_ptr(), ub);
                        for j in (0..4).filter(|&j| m[j] != 0 && rows.start + 16 * i + 4 * g + j < rows.end) {
                            keep(rows.start + 16 * i + 4 * g + j, u[j]);
                        }
                    }
                }
            }
        }
    }
    // x86: pshufb, 128 or 256 bits at a time, as the machine has it (`x86::sketch_sweep`)
    #[cfg(target_arch = "x86_64")]
    if !x86::sketch_sweep(x86::isa(), s, list, rows.clone(), q, reach, cut, keep) {
        sketch_sweep_plain(s, list, rows, q, reach, cut, keep)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    sketch_sweep_plain(s, list, rows, q, reach, cut, keep)
}

/// (upper bound, id), ordered so the heap's top is the largest kept.
#[derive(PartialEq, PartialOrd)]
struct Kept(f64, u64);
impl Eq for Kept {}
impl Ord for Kept {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.partial_cmp(o).unwrap()
    }
}

/// The dot product of two int8 runs of the same length, a multiple of 16.
// ponytail: NEON with the dot-product extension only (every Apple Silicon and ARMv8.4 core);
// other targets take the plain loop, which the compiler vectorizes as it can.
#[inline(always)]
fn dot(a: &[i8], b: &[i8]) -> i32 {
    debug_assert!(a.len() == b.len() && a.len() % 16 == 0);
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    // SAFETY: both runs hold a.len() bytes, a multiple of 16 (asserted), read 16 at a time.
    unsafe {
        #[cfg(miri)]
        use crate::miri::vdotq_s32;
        use std::arch::aarch64::*;
        assert!(a.len() == b.len() && a.len() % 16 == 0, "int8 runs of the same length, a multiple of 16");
        let (mut s0, mut s1, mut i) = (vdupq_n_s32(0), vdupq_n_s32(0), 0);
        while i + 32 <= a.len() {
            s0 = vdotq_s32(s0, vld1q_s8(a.as_ptr().add(i)), vld1q_s8(b.as_ptr().add(i)));
            s1 = vdotq_s32(s1, vld1q_s8(a.as_ptr().add(i + 16)), vld1q_s8(b.as_ptr().add(i + 16)));
            i += 32;
        }
        if i < a.len() {
            s0 = vdotq_s32(s0, vld1q_s8(a.as_ptr().add(i)), vld1q_s8(b.as_ptr().add(i)));
        }
        vaddvq_s32(vaddq_s32(s0, s1))
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
    a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
}

/// a + b c, in one instruction where the machine has one (rounding once instead of twice only
/// helps the bounds below); without it `mul_add` would be a library call per product.
#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { b.mul_add(c, a) } else { a + b * c }
}

/// What a sum of f32 products can be off by, as a share of the sum of their magnitudes, when no
/// term passes through more than `depth` additions: gamma = h u / (1 - h u), u = 2^-24, with
/// h = depth + 1 for the product's own rounding (Higham, Accuracy and Stability, section 4.2),
/// and u more for an operand narrowed from f64.
fn sum_error(depth: usize) -> f64 {
    let (u, h) = (f32::EPSILON as f64 / 2.0, (depth + 1) as f64);
    h * u / (1.0 - h * u) + u
}

/// <b, a> in f32, in sixteen running sums.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn dot_f32(b: &[f32], a: &[f32]) -> f32 {
    let mut s = [0f32; 16];
    let (cb, ca) = (b.chunks_exact(16), a.chunks_exact(16));
    let (rb, ra) = (cb.remainder(), ca.remainder());
    for (b, a) in cb.zip(ca) {
        for i in 0..16 {
            s[i] = fma(s[i], b[i], a[i]);
        }
    }
    finish_dot(&s, rb, ra)
}

/// The end of `dot_f32`: its sixteen running sums added up in order, plus the products past the
/// last sixteen (`b` and `a` are those).
#[inline(always)]
fn finish_dot(s: &[f32; 16], b: &[f32], a: &[f32]) -> f32 {
    let tail: f32 = b.iter().zip(a).map(|(&b, &a)| b * a).sum();
    s.iter().sum::<f32>() + tail
}

/// A = basis a in f32, each coordinate in sixteen running sums; the rounding this leaves in A is
/// `rotation_error`. Where written by hand, four rows go at a time so each piece of `a` is loaded
/// once for the four: loads, not multiplications, are what a matrix-vector product waits for.
/// (NEON, and x86 with AVX2 or AVX-512, do the same sums in the same order: the same A, bit for
/// bit, and on x86 built with FMA the same A as on ARM.)
fn rotate(basis: &[f32], a: &[f32]) -> Vec<f64> {
    let d = a.len();
    #[cfg(target_arch = "x86_64")]
    if let Some(out) = x86::rotate(x86::isa(), basis, a) {
        return out;
    }
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        debug_assert!(basis.len() % (4 * d) == 0, "the padded dimension is a multiple of 16");
        let mut out = Vec::with_capacity(basis.len() / d);
        for block in basis.chunks_exact(4 * d) {
            // SAFETY: every load is of 4 floats starting below d - 3 in `a` or in a d-long row of the block;
            // every store is of 4 floats at 4 v < 16 in `sums`.
            unsafe {
                let (p, q) = (block.as_ptr(), a.as_ptr());
                let mut s = [[vdupq_n_f32(0.0); 4]; 4];
                let mut j = 0;
                while j + 16 <= d {
                    let av = [vld1q_f32(q.add(j)), vld1q_f32(q.add(j + 4)), vld1q_f32(q.add(j + 8)), vld1q_f32(q.add(j + 12))];
                    for (r, s) in s.iter_mut().enumerate() {
                        for v in 0..4 {
                            s[v] = vfmaq_f32(s[v], vld1q_f32(p.add(r * d + j + 4 * v)), av[v]);
                        }
                    }
                    j += 16;
                }
                for (r, s) in s.iter().enumerate() {
                    // the sixteen sums added up in `dot_f32`'s order (lane i of s[v] is its s[4 v + i])
                    let mut sums = [0f32; 16];
                    s.iter().enumerate().for_each(|(v, &x)| vst1q_f32(sums.as_mut_ptr().add(4 * v), x));
                    out.push(finish_dot(&sums, &block[r * d + j..(r + 1) * d], &a[j..]) as f64);
                }
            }
        }
        out
    }
    #[cfg(not(target_arch = "aarch64"))]
    basis.chunks_exact(d).map(|row| dot_f32(row, a) as f64).collect()
}

/// `rotate` for each of several rows of the same length: the same A for each, bit for bit, the
/// basis read once for all of them where a kernel does it.
fn rotate_many(basis: &[f32], rows: &[&[f32]]) -> Vec<Vec<f64>> {
    #[cfg(target_arch = "x86_64")]
    if let Some(out) = x86::rotate_many(x86::isa(), basis, rows) {
        return out;
    }
    rows.iter().map(|a| rotate(basis, a)).collect()
}

/// How far `rotate` can leave the rotated query from the exact one, as a share of |a| (plus an
/// absolute part for underflow). A term passes through at most d/16 additions in its running sum
/// and 17 after it; a row of the basis is no longer than sqrt(1 + kappa), so a coordinate is off by
/// at most `sum_error` |row| |a|; and there are dp coordinates.
fn rotation_error(d: usize, dp: usize, kappa: f64) -> (f64, f64) {
    ((dp as f64).sqrt() * sum_error(d / 16 + 17) * (1.0 + kappa).sqrt() * 1.01, (dp as f64).sqrt() * d as f64 * 1.5e-45)
}

/// The basis rounded to f16 (to nearest, ties to even), for the searches that need not prove: the
/// rotation is a pass over the whole basis for every query, from the last-level cache at best (at
/// 3,072 dimensions 2,720 rows, 33 MB in f32; half of a backend's time at 32 lists), and this
/// copy is half its bytes. Made from the stored f32 basis the first time such a search runs on a
/// segment, and kept beside it (dp x d x 2 bytes: 17 MB at 3,072 dimensions, 3.8 MB at 1,536); the
/// stored format is the same. Searches that prove, and encoding, use the f32 basis.
///
/// What it changes in A is not bounded the way f32 arithmetic is. Each entry is off by its
/// rounding, E = B16 - B, at most half the f16 spacing there; |E a| is at most |E| |a| (spectral
/// norm), and the cheap bound on that, |E|_F, is 1.1e-2 |a| at 3,072 dimensions, sixteen times
/// what f32's rounding is charged there (`rotation_error`, 6.6e-4): charged so, it would widen
/// every bound by that much. (|E| itself is 4.0e-4 there, measured; nothing cheap bounds it.) The
/// roundings are what a row's codes are (`noise` in `scan`): about uniform within half a spacing,
/// and independent, so a row's error in <A, y>, <E a, y> = sum e_ij a_j y_i, has mean 0 and a
/// variance of sum var(e_ij) a_j^2 y_i^2, at most `sigma`^2 |a|^2 |y|^2 with `sigma` the
/// standard deviation of a rounding on the coarsest spacing of any entry (half of it over sqrt 3);
/// and |E a|^2 has a mean of sum_j a_j^2 (sum_i var(e_ij)), at most `column`^2 |a|^2. A search
/// that need not prove counts them so (`HALF_DEVIATIONS`). Measured, the model holds: on 50
/// queries at 3,072 dimensions |E a| was 1.96e-4 |a| (to 2.02e-4), the root of the entries' mean
/// square rounding times sqrt(dp); at 1,536, 1.87e-4 (to 1.93e-4).
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) struct HalfBasis {
    bits: Vec<u16>,
    /// What rounding one entry to f16 can have as standard deviation, at most.
    sigma: f64,
    /// The root of the most that a column's roundings' variances add up to.
    column: f64,
}

#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
impl HalfBasis {
    /// `None` for a basis with an entry past 2 or not finite (a basis's rows are no longer than
    /// sqrt(1 + kappa); f16 ends at 65,504).
    fn of(basis: &[f32], d: usize) -> Option<HalfBasis> {
        let most = basis.iter().fold(0f32, |m, &x| if x.abs() > m || x.is_nan() { x.abs() } else { m });
        if !(most <= 2.0) {
            return None;
        }
        // Half the f16 spacing in [2^e, 2^(e + 1)) is 2^(e - 11), with e at least -14 (below it the
        // spacing is the subnormals', 2^-24); an entry that rounds up into the next power of two
        // was still rounded on its own spacing. A rounding within half a spacing h has a variance
        // of h^2 / 3; a zero is exact (the padding rows past d are all zeros).
        // (h^2 = 2^(2e - 22), built from its bits: `powi` cost 200 ms a segment at 3,072 dimensions)
        let var = |x: f32| if x == 0.0 { 0.0 } else { f64::from_bits(((2 * ((((x.to_bits() >> 23) & 0xff) as i64 - 127).max(-14) - 11) + 1023) as u64) << 52) / 3.0 };
        let (mut bits, mut columns) = (Vec::with_capacity(basis.len()), vec![0f64; d]);
        for row in basis.chunks_exact(d) {
            for (c, &x) in columns.iter_mut().zip(row) {
                *c += var(x);
                bits.push(half_of(x));
            }
        }
        let column = columns.iter().fold(0f64, |m, &c| m.max(c)).sqrt();
        Some(HalfBasis { bits, sigma: var(most.max(f32::MIN_POSITIVE)).sqrt(), column })
    }

    /// A from this copy (`rotate_half_plain`'s sums, on a kernel); `None` where there is none.
    fn rotate(&self, a: &[f32]) -> Option<Vec<f64>> {
        #[cfg(target_arch = "x86_64")]
        return x86::rotate_half(x86::isa(), &self.bits, a);
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = a;
            None
        }
    }
}

/// The basis as int16 codes with one scale a row (B~ = scale m, m in -32767..=32767), for any
/// search, proofs included: the rotation reads the whole basis for every query (1.5 MB at 768
/// dimensions in f32, most of what a filtered search reads), and this copy is half its bytes.
/// Made by the build from the f32 basis (`ShortMade`) and stored in the segment, in a section of
/// its own after the read checks' (`MAGIC_10`, `BuildOptions::short_basis`), with its proved
/// bound: every process that maps the segment reads the same pages, and none makes a copy. A
/// search reads it only where its host locked its pages and the kernel checked it once
/// (`Segment::trust_short_basis`); elsewhere it rotates with the f32 basis, as before.
///
/// What it changes in A is E a, E = B - B~, and |E a| <= |E| |a| with |E| the spectral norm.
/// Unlike the f16 copy's, this one is proved, not estimated: `error` is an upper bound on |E|,
/// found when the copy is made (`spectral_bound`). Each entry is off by at most half its row's
/// scale, and the entries' errors are close to independent, so |E| is near the root of their
/// mean square times sqrt(dp) + sqrt(d); the cheap bounds (|E|_F, or the largest row's sum) are
/// 10 to 20 times that, and charged so they would widen every bound by more than f32's own
/// rounding does (`rotation_error`).
///
/// The sums are `rotate`'s, on the codes (exact in f32) instead of the entries, so they owe what
/// `rotate` owes on rows of length |B~_i|, which `ShortMade::of` holds within 1e-3 of |B_i| (the
/// 1.01 in `rotation_error` covers it); each coordinate is then its f32 sum times the row's scale,
/// an f32 too, so the product is exact in f64.
///
/// The section, `short_section_bytes(dp, d)` long: |E| at most (an f64), the dp scales (f32),
/// zeros to the next 64 bytes, then the dp x d codes (i16), row after row.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) struct ShortBasis<'a> {
    codes: &'a [i16],
    scale: &'a [f32],
    /// |E| at most: |E a| <= error |a| for every a.
    pub(crate) error: f64,
    /// The section's bytes, as stored (what a fold copies, and what the read checks cover).
    pub(crate) raw: &'a [u8],
}

/// Where the codes start in the section of a basis of `dp` rows.
fn short_codes_at(dp: usize) -> usize {
    (8 + 4 * dp).next_multiple_of(64)
}

/// Bytes of the section that holds the int16 copy of a basis of `dp` rows of `d` entries.
pub(crate) fn short_section_bytes(dp: usize, d: usize) -> usize {
    short_codes_at(dp) + 2 * dp * d
}

impl<'a> ShortBasis<'a> {
    /// The copy in its section's bytes (`raw`), for a basis of `dp` rows of `d` entries: an error
    /// for a section of another length or not aligned to 8. Its numbers are not looked at here:
    /// a search reads them only once they match their checksum (`Segment::trust_short_basis`).
    pub(crate) fn view(raw: &'a [u8], dp: usize, d: usize) -> std::io::Result<ShortBasis<'a>> {
        let bad = |what: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("calipers segment: the int16 basis {what}"));
        let at = short_codes_at(dp);
        if dp.checked_mul(d).and_then(|x| x.checked_mul(2)).and_then(|x| x.checked_add(at)) != Some(raw.len()) {
            return Err(bad("does not fit the header"));
        }
        if raw.as_ptr() as usize % 8 != 0 {
            return Err(bad("is not aligned to 8 bytes"));
        }
        // SAFETY: in bounds (the length is checked above); aligned (the section to 8, the scales at
        // byte 8, the codes at a multiple of 64); i16 and f32 are valid for any bits.
        let (scale, codes) = unsafe { (std::slice::from_raw_parts(raw.as_ptr().add(8).cast::<f32>(), dp), std::slice::from_raw_parts(raw.as_ptr().add(at).cast::<i16>(), dp * d)) };
        let error = f64::from_le_bytes(raw[..8].try_into().unwrap());
        Ok(ShortBasis { codes, scale, error, raw })
    }

    /// Whether its numbers are what a build writes: |E| finite and not negative, each scale
    /// finite and not negative. (Checked once the section matches its checksum: a build writes
    /// no other.)
    pub(crate) fn sane(&self) -> bool {
        self.error.is_finite() && self.error >= 0.0 && self.scale.iter().all(|s| s.is_finite() && *s >= 0.0)
    }

    /// A from this copy (`rotate_short_plain`'s sums, on a kernel); `None` where there is none.
    fn rotate(&self, a: &[f32]) -> Option<Vec<f64>> {
        #[cfg(target_arch = "x86_64")]
        return x86::rotate_short(x86::isa(), self.codes, self.scale, a);
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = a;
            None
        }
    }
}

/// Whether searches on this machine can rotate the query with a basis's int16 copy (x86 with AVX2:
/// the only kernels there are). Elsewhere a stored copy is never read, so a host need not have a
/// build store one (`BuildOptions::short_basis`) nor lock one in memory (`Segment::short_basis_bytes`).
pub fn rotates_short() -> bool {
    #[cfg(target_arch = "x86_64")]
    return x86::has_rotate_short(x86::isa());
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// The int16 copy of a basis as a build makes it, before it is stored (`section`).
pub(crate) struct ShortMade {
    codes: Vec<i16>,
    scale: Vec<f32>,
    error: f64,
}

/// The most work (n^2 k multiply-adds for the Gram matrix of a dp x d basis, n the smaller of
/// the two) that making the copy may cost: about 25 ms in all at 768 dimensions (512 rows,
/// Cohere's basis), growing with n^2 k. Past it, the build stores no copy and searches rotate
/// with the f32 basis.
const SHORT_WORK: f64 = 2e9;

/// Power-iteration steps for the estimate of |E|^2 that `spectral_bound` then proves.
const POWER_STEPS: usize = 120;

impl ShortMade {
    /// `None` for a basis with an entry not finite, a row the codes would lengthen by more than
    /// 1e-3, too much work (`SHORT_WORK`), or no bound proved.
    pub(crate) fn of(basis: &[f32], d: usize) -> Option<ShortMade> {
        if d == 0 || basis.len() % d != 0 || basis.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let rows = basis.len() / d;
        let (n, k) = (rows.min(d) as f64, rows.max(d) as f64);
        if n * n * k > SHORT_WORK {
            return None;
        }
        let (mut codes, mut scale, mut e) = (Vec::with_capacity(basis.len()), Vec::with_capacity(rows), Vec::with_capacity(basis.len()));
        for row in basis.chunks_exact(d) {
            let most = row.iter().fold(0f32, |m, &x| m.max(x.abs()));
            // (one step up, so that no entry divided by it rounds past 32767)
            let s = if most == 0.0 { 0f32 } else { ((most as f64 / 32767.0) as f32).next_up() };
            let (mut long, mut short) = (0f64, 0f64);
            for &x in row {
                let m = if s == 0.0 { 0.0 } else { (x as f64 / s as f64).round() };
                if !(m.abs() <= 32767.0) {
                    return None;
                }
                codes.push(m as i16);
                // s m is exact in f64 (24 bits by 16); the difference is rounded once, at most
                // by 2^-53 of itself (`spectral_bound` charges it)
                let t = s as f64 * m;
                e.push(x as f64 - t);
                long += x as f64 * x as f64;
                short += t * t;
            }
            if short > long * (1.0 + 2e-3) {
                return None;
            }
            scale.push(s);
        }
        let error = spectral_bound(&e, rows, d)?;
        Some(ShortMade { codes, scale, error })
    }

    /// Its section's bytes (`ShortBasis`): `short_section_bytes(dp, d)` of them.
    pub(crate) fn section(&self) -> Vec<u8> {
        let dp = self.scale.len();
        let mut out = vec![0u8; short_codes_at(dp) + 2 * self.codes.len()];
        out[..8].copy_from_slice(&self.error.to_le_bytes());
        for (i, s) in self.scale.iter().enumerate() {
            out[8 + 4 * i..][..4].copy_from_slice(&s.to_le_bytes());
        }
        let at = short_codes_at(dp);
        for (i, c) in self.codes.iter().enumerate() {
            out[at + 2 * i..][..2].copy_from_slice(&c.to_le_bytes());
        }
        out
    }
}

/// <x, y> in f64 in eight running sums (the order, and whether a product is fused into its sum,
/// do not matter to the bounds that use it). On x86 with FMA, compiled for it, chosen when the
/// program runs: a host built for the baseline would otherwise make each `mul_add` a library call
/// (it made a 768-dimension `ShortBasis` take 6.6 s instead of 30 ms).
fn dot64(x: &[f64], y: &[f64]) -> f64 {
    #[inline(always)]
    fn sums(x: &[f64], y: &[f64], fused: bool) -> f64 {
        let mut s = [0f64; 8];
        let (cx, cy) = (x.chunks_exact(8), y.chunks_exact(8));
        let tail: f64 = cx.remainder().iter().zip(cy.remainder()).map(|(a, b)| a * b).sum();
        for (a, b) in cx.zip(cy) {
            for i in 0..8 {
                s[i] = if fused { a[i].mul_add(b[i], s[i]) } else { s[i] + a[i] * b[i] };
            }
        }
        s.iter().sum::<f64>() + tail
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn fused(x: &[f64], y: &[f64]) -> f64 {
            sums(x, y, true)
        }
        static FMA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *FMA.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            // SAFETY: the machine has AVX2 and FMA (checked).
            return unsafe { fused(x, y) };
        }
    }
    sums(x, y, cfg!(any(target_arch = "aarch64", target_feature = "fma")))
}

/// Cholesky of the n x n symmetric matrix `m` (row-major; the lower triangle is read and left
/// holding the factor R', row by row), in plain inner products: true if every pivot was positive.
/// Then R'R = m + dm with |dm| <= gamma_(n+1) |R'| |R| entry by entry (Higham, Accuracy and
/// Stability, theorem 10.3), whatever order each inner product is summed in.
fn cholesky(m: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let (done, rest) = m.split_at_mut(j * n);
        let row = &mut rest[..n];
        for k in 0..j {
            let rk = &done[k * n..k * n + k];
            row[k] = (row[k] - dot64(&row[..k], rk)) / done[k * n + k];
        }
        let p = row[j] - dot64(&row[..j], &row[..j]);
        if !(p > 0.0 && p.is_finite()) {
            return false;
        }
        row[j] = p.sqrt();
    }
    true
}

/// An upper bound on the spectral norm of the rows x d matrix `e` (row-major), proved in floating
/// point: G = E E' (or E' E, the smaller; the same largest eigenvalue, |E|^2) in f64, an estimate
/// t of its largest eigenvalue from power iteration, and then a Cholesky factor of t I - G, which
/// exists only if t is at least that eigenvalue (else t grows by 3% and it tries again). What the
/// arithmetic can be off by is charged: the products in G by gamma_k |E|_F^2 (k the inner
/// dimension), the factor by gamma_(n+1) |R|_F^2, the diagonal t - G_ii by its own rounding, and
/// the entries of `e` by their one rounding each. `None` if no factor is found in 40 tries.
fn spectral_bound(e: &[f64], rows: usize, d: usize) -> Option<f64> {
    #[cfg(miri)]
    use crate::miri::matmul;
    #[cfg(not(miri))]
    use faer::linalg::matmul::matmul;
    use faer::{Accum, Mat, MatRef, Par};
    let (n, k) = (rows.min(d), rows.max(d));
    if n == 0 {
        return Some(0.0);
    }
    let em = MatRef::from_row_major_slice(e, rows, d);
    let mut gm = Mat::<f64>::zeros(n, n);
    // (one thread: this runs inside a database backend)
    if rows <= d {
        matmul(gm.as_mut(), Accum::Replace, em, em.transpose(), 1.0, Par::Seq);
    } else {
        matmul(gm.as_mut(), Accum::Replace, em.transpose(), em, 1.0, Par::Seq);
    }
    // symmetric, row-major (the lower triangle's copy, so both halves are the same numbers)
    let g: Vec<f64> = (0..n * n).map(|x| { let (i, j) = (x / n, x % n); if j <= i { gm[(i, j)] } else { gm[(j, i)] } }).collect();
    drop(gm);
    let gamma = |m: usize| {
        let x = m as f64 * f64::EPSILON / 2.0;
        x / (1.0 - x)
    };
    let frob2: f64 = e.iter().map(|v| v * v).sum::<f64>() * (1.0 + gamma(e.len() + 1));
    if !frob2.is_finite() {
        return None;
    }
    if frob2 == 0.0 {
        return Some(0.0);
    }
    // the estimate (from a fixed start of signs, unlikely to be at right angles to the top
    // eigenvector; the Rayleigh quotient is below the largest eigenvalue of G, so it is only where
    // to start)
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut v: Vec<f64> = (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if state & 1 == 1 { 1.0 } else { -1.0 }
        })
        .collect();
    let mut w = vec![0f64; n];
    let mut estimate = 0f64;
    for _ in 0..POWER_STEPS {
        let len = dot64(&v, &v).sqrt();
        v.iter_mut().for_each(|x| *x /= len);
        w.iter_mut().zip(g.chunks_exact(n)).for_each(|(o, row)| *o = dot64(row, &v));
        estimate = estimate.max(dot64(&v, &w));
        std::mem::swap(&mut v, &mut w);
    }
    let product = gamma(k + 2) * frob2 * (1.0 + 1e-6);
    let mut t = (estimate * 1.03).max(frob2 / n as f64).max(f64::MIN_POSITIVE);
    let mut m = vec![0f64; n * n];
    for _ in 0..40 {
        m.iter_mut().zip(&g).for_each(|(o, &x)| *o = -x);
        let mut diag = 0f64;
        for i in 0..n {
            m[i * n + i] = t - g[i * n + i];
            diag = diag.max(m[i * n + i].abs());
        }
        if cholesky(&mut m, n) {
            let r2: f64 = (0..n).map(|i| dot64(&m[i * n..i * n + i + 1], &m[i * n..i * n + i + 1])).sum::<f64>() * (1.0 + 1e-6);
            // lambda_max(G) <= t + gamma |R|_F^2 + (rounding of t - G_ii) + (the products in G);
            // gamma of 4 n, not n + 1, for any factor-order difference in what Higham assumes
            let most = t + gamma(4 * n + 4) * r2 + 2.0 * f64::EPSILON * diag + product;
            // |E| <= |E^| + |E - E^| (each entry of e rounded once: at most 2^-53 |E|_F)
            let bound = most.sqrt() * (1.0 + 1e-12) + f64::EPSILON * frob2.sqrt();
            return bound.is_finite().then_some(bound);
        }
        t *= 1.03;
    }
    None
}

/// `rotate` of the int16 copy in plain loops: each row widened to f32 (exactly), `dot_f32`'s
/// sums, then times the row's scale in f64 (exactly).
#[cfg(test)]
fn rotate_short_plain(codes: &[i16], scale: &[f32], a: &[f32]) -> Vec<f64> {
    codes.chunks_exact(a.len()).zip(scale).map(|(row, &s)| dot_f32(&row.iter().map(|&m| m as f32).collect::<Vec<f32>>(), a) as f64 * s as f64).collect()
}

/// Leading coordinates of the centres that `Lead` keeps.
const LEAD: usize = 64;
/// Fewer lists than this are ranked whole to file a new row: that costs little. (Under Miri, which
/// has no time for a segment of a thousand lists, few enough for a small one to come here.)
const LEAD_LISTS: usize = if cfg!(miri) { 32 } else { 1024 };

/// The centres' first `LEAD` coordinates again, so that filing a new row (`Segment::encode`) need
/// not rank every centre whole, yet files it under the same list as if it had.
///
/// A centre's rank is scale <w, code> - half (`rank`). Past `LEAD`, for any weights s_j > 0,
/// scale sum w_j code_j = scale sum (w_j / s_j) (code_j s_j) is at most scale |w_rest / s|
/// |code_rest s| (Cauchy-Schwarz). So a centre ranks at most scale <w_lead, code_lead> - half +
/// scale |w_rest / s| |code_rest s|, a bound read from `LEAD` bytes a centre where ranking it whole
/// reads `cd` (128 at 768 dimensions and up). The centre whose bound is highest is ranked whole;
/// the list ranked first is among the centres whose bound reaches that rank, and only those are
/// ranked whole besides. With s the steps (the centres' own units, where the bound is tightest),
/// on Cohere's 1M rows in 15,627 lists that was a median of 6 centres (99th percentile 366, most
/// 1,582) for 3,000 of its rows.
///
/// Laid out for vpdpbusd: sixteen centres a block, and in a block, for each four coordinates, the
/// sixteen centres' four codes, moved up by 128: one instruction adds four coordinates to sixteen
/// centres' sums. Made from the segment the first time a row is filed (one pass over the
/// centres), and kept beside it.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) struct Lead {
    blocks: Vec<u8>,
    /// Per centre, padded to a multiple of sixteen: its half (infinite past the last centre), and
    /// |code_rest s| rounded up.
    half: Vec<f32>,
    rest: Vec<f32>,
    /// 1 / s_j for each coordinate past `LEAD`.
    inverse: Vec<f64>,
    /// The largest |code| (of all `cd` coordinates), |half| and rest of any centre: what the terms
    /// of a rank or a bound are at most, for what rounding can move them by (`nearest`).
    most: (f64, f64, f64),
}

#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
impl Lead {
    /// `None` where the machine has no kernel for it, or the segment too few lists or too few
    /// centre coordinates for it to pay.
    fn of(seg: &Segment) -> Option<Lead> {
        let (lists, cd) = (seg.lists(), seg.cd);
        #[cfg(target_arch = "x86_64")]
        let kernel = x86::isa() == x86::Isa::Vnni;
        #[cfg(not(target_arch = "x86_64"))]
        let kernel = false;
        if !kernel || lists < LEAD_LISTS || cd <= LEAD {
            return None;
        }
        let s: Vec<f64> = seg.step[..cd].iter().map(|&s| if s > 0.0 && s.is_finite() { s as f64 } else { 1.0 }).collect();
        let padded = lists.next_multiple_of(16);
        let (mut blocks, mut half, mut rest) = (vec![0x80u8; padded * LEAD], vec![f32::INFINITY; padded], vec![0f32; padded]);
        let mut most = (0f64, 0f64, 0f64);
        for l in 0..lists {
            let c = &seg.cent.codes[l * cd..][..cd];
            let block = &mut blocks[l / 16 * 16 * LEAD..][..16 * LEAD];
            for (j, &x) in c[..LEAD].iter().enumerate() {
                block[j / 4 * 64 + l % 16 * 4 + j % 4] = x as u8 ^ 0x80;
            }
            half[l] = seg.cent.meta[l][3];
            let r = c[LEAD..].iter().zip(&s[LEAD..]).map(|(&x, &s)| (x as f64 * s).powi(2)).sum::<f64>().sqrt();
            rest[l] = ((r * (1.0 + 1e-9)) as f32).next_up();
            let norm = c.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            most = (most.0.max(norm), most.1.max((half[l] as f64).abs()), most.2.max(rest[l] as f64));
        }
        if !(most.1.is_finite() && most.2.is_finite()) {
            return None; // (a centre whose half or rest is not finite: rank them whole)
        }
        Some(Lead { blocks, half, rest, inverse: s[LEAD..].iter().map(|&s| 1.0 / s).collect(), most })
    }

    /// `Segment::nearest_list`, from the bounds.
    #[cfg(target_arch = "x86_64")]
    fn nearest(&self, seg: &Segment, w: &[i8], scale: f32) -> u32 {
        self.nearest_many(seg, &[(w.to_vec(), scale)])[0]
    }

    /// `nearest` for each of several routes: the centres' leading coordinates read once for up to
    /// sixteen of them at a time.
    #[cfg(target_arch = "x86_64")]
    fn nearest_many(&self, seg: &Segment, routes: &[(Vec<i8>, f32)]) -> Vec<u32> {
        thread_local! {
            static BOUNDS: std::cell::RefCell<Vec<Vec<f32>>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        BOUNDS.with(|b| {
            let mut ubs = b.borrow_mut();
            let mut lists = Vec::with_capacity(routes.len());
            for group in routes.chunks(16) {
                if ubs.len() < group.len() {
                    ubs.resize_with(group.len(), Vec::new);
                }
                ubs.iter_mut().for_each(|ub| ub.resize(self.half.len(), 0.0));
                let rows: Vec<(&[i8], f32, f32)> = group.iter().map(|(w, scale)| {
                    let rest = w[LEAD..].iter().zip(&self.inverse).map(|(&x, &i)| (x as f64 * i).powi(2)).sum::<f64>().sqrt();
                    (&w[..], *scale, ((*scale as f64 * rest * (1.0 + 1e-9)) as f32).next_up())
                }).collect();
                let tops = x86::lead_bounds(&self.blocks, &self.half, &self.rest, &rows, &mut ubs[..group.len()]);
                for ((&(w, scale, sw), ub), top) in rows.iter().zip(ubs.iter()).zip(tops) {
                    // The rank of the centre whose bound is highest: the centre ranked first ranks at
                    // least that, so its bound reaches it, give or take what f32 arithmetic moves a
                    // rank and a bound by (a few roundings each of terms no larger than `most` says:
                    // 1e-5 of them is more than a hundred times that).
                    let mut one = [(0f32, top)];
                    rank_some(&seg.cent, w, scale, &mut one);
                    let wn = w.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
                    let slack = 1e-5 * (scale as f64 * wn * self.most.0 + self.most.1 + sw as f64 * self.most.2) + 1e-30;
                    let bar = ((-one[0].0 as f64 - slack) as f32).next_down();
                    let mut order = Vec::new();
                    x86::lead_over(ub, seg.lists(), bar, &mut order);
                    rank_some(&seg.cent, w, scale, &mut order);
                    // the highest rank, the last of equals (as `nearest_whole`): `order` is by list
                    lists.push(order.iter().fold((f32::INFINITY, top), |m, &(r, l)| if r <= m.0 { (r, l) } else { m }).1 as u32);
                }
            }
            lists
        })
    }
}

/// x (finite, below 65,520 in size) rounded to the nearest f16, ties to even, as its bits.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn half_of(x: f32) -> u16 {
    let (sign, b) = (((x.to_bits() >> 16) & 0x8000) as u16, x.to_bits() & 0x7fff_ffff);
    if b < 0x3880_0000 {
        // below 2^-14: a multiple of 2^-24 (scaling by 2^24 is exact); 1,024 of them is 2^-14, whose bits these are too
        return sign | (f32::from_bits(b) * 16_777_216.0).round_ties_even() as u16;
    }
    // the exponent rebiased (127 to 15), the top ten of the 23 fraction bits, and the 13 below rounded
    // into them (a carry out of the fraction moves the exponent up, as it should)
    let (h, rest) = ((((b >> 23) - 112) << 10) | ((b >> 13) & 0x3ff), b & 0x1fff);
    sign | (h + (rest > 0x1000 || (rest == 0x1000 && h & 1 == 1)) as u32) as u16
}

/// The f32 an f16's bits stand for (exact: every f16 is an f32).
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn from_half(h: u16) -> f32 {
    let (sign, e, m) = (((h & 0x8000) as u32) << 16, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    match e {
        0 => f32::from_bits(sign | (m as f32 / 16_777_216.0).to_bits()),
        31 => f32::from_bits(sign | 0x7f80_0000 | (m << 13)),
        _ => f32::from_bits(sign | ((e + 112) << 23) | (m << 13)),
    }
}

/// `rotate` of the f16 copy in plain loops: each row widened to f32, then `dot_f32`'s sums.
#[cfg(test)]
fn rotate_half_plain(basis: &[u16], a: &[f32]) -> Vec<f64> {
    basis.chunks_exact(a.len()).map(|row| dot_f32(&row.iter().map(|&h| from_half(h)).collect::<Vec<f32>>(), a) as f64).collect()
}

/// `dot` for a single row, where the scan goes a row at a time: on x86 the machine's own
/// instructions, chosen when the program runs (exact, so the same number).
#[inline(always)]
fn dot_row(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if let Some(x) = x86::dot(x86::isa(), a, b) {
        return x;
    }
    dot(a, b)
}

/// <code, w> for a row of a level of 4 bits (`codes` its w / 2 bytes, packed as `NIBBLE` says) and
/// int8 weights; `bias` is `NIBBLE` sum(w). Exact: the nibbles times the weights, less the bias.
#[inline(always)]
fn dot4(codes: &[i8], w: &[i8], bias: i32) -> i32 {
    let h = codes.len();
    debug_assert!(w.len() == 2 * h && h % 16 == 0);
    let (lo, hi) = w.split_at(h);
    let mut s = 0i32;
    for ((&b, &x), &y) in codes.iter().zip(lo).zip(hi) {
        let b = b as u8;
        s += (b & 15) as i32 * x as i32 + (b >> 4) as i32 * y as i32;
    }
    s - bias
}

/// `NIBBLE` sum(w): what `dot4` takes off.
fn nibble_bias(w: &[i8]) -> i32 {
    NIBBLE * w.iter().map(|&x| x as i32).sum::<i32>()
}

/// `dot_row` for a row of a level of 4 bits.
#[inline(always)]
fn dot_row4(codes: &[i8], w: &[i8], bias: i32) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if let Some(x) = x86::dot4(x86::isa(), codes, w, bias) {
        return x;
    }
    dot4(codes, w, bias)
}

/// A row's dot products with a level's weights and its fine weights (0 if it has none), whatever
/// the level's bits.
#[inline(always)]
fn level_dots(l: &Level, q: &QLevel, r: usize) -> (i32, i32) {
    let codes = l.row(r);
    if l.bits == 4 {
        (dot_row4(codes, &q.w, q.bias), if q.fine.is_empty() { 0 } else { dot_row4(codes, &q.fine, q.fine_bias) })
    } else {
        (dot_row(codes, &q.w), if q.fine.is_empty() { 0 } else { dot_row(codes, &q.fine) })
    }
}

/// `dot_codes` of one row on each of `levels`, with the weights of every coordinate (`w`): what
/// `bounds` adds up. On x86 one kernel does every level of the row, the levels' sums in flight
/// together; each level's number is `dot_codes`', bit for bit (a level of 4 bits as its codes
/// unpacked).
#[inline(always)]
fn level_sums(levels: &[Level], r: usize, w: &[f32], out: &mut [f32; crate::MAX_LEVELS]) {
    #[cfg(target_arch = "x86_64")]
    if x86::level_sums(x86::isa(), levels, r, w, out) {
        return;
    }
    let mut unpacked = Vec::new();
    for (l, o) in levels.iter().zip(out.iter_mut()) {
        let (width, codes) = (l.hi - l.lo, l.row(r));
        *o = if l.bits == 4 {
            unpacked.resize(width, 0);
            unpack4(codes, &mut unpacked);
            dot_codes(&unpacked, &w[l.lo..l.hi])
        } else {
            dot_codes(codes, &w[l.lo..l.hi])
        };
    }
}

/// <codes, w> for unrounded weights, in f32 in sixteen running sums (off by `sum_error`).
fn dot_codes(codes: &[i8], w: &[f32]) -> f32 {
    let mut s = [0f32; 16];
    for (c, w) in codes.chunks_exact(16).zip(w.chunks_exact(16)) {
        for i in 0..16 {
            s[i] = fma(s[i], c[i] as f32, w[i]);
        }
    }
    s.iter().sum()
}

/// <w, code> for four rows of 16 P bytes each, starting at `rows`: one sum a row.
///
/// # Safety
/// `rows` points at 64 P readable bytes.
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
unsafe fn dots4<const P: usize>(rows: *const i8, w: &[std::arch::aarch64::int8x16_t; P]) -> std::arch::aarch64::int32x4_t {
    // SAFETY: the caller's.
    unsafe {
        #[cfg(miri)]
        use crate::miri::vdotq_s32;
        use std::arch::aarch64::*;
        let mut d = [vdupq_n_s32(0); 4];
        for (i, d) in d.iter_mut().enumerate() {
            let row = rows.add(i * 16 * P);
            let mut other = vdupq_n_s32(0); // two running sums a row
            for p in (0..P).step_by(2) {
                *d = vdotq_s32(*d, vld1q_s8(row.add(16 * p)), w[p]);
                if p + 1 < P {
                    other = vdotq_s32(other, vld1q_s8(row.add(16 * p + 16)), w[p + 1]);
                }
            }
            *d = vaddq_s32(*d, other);
        }
        vpaddq_s32(vpaddq_s32(d[0], d[1]), vpaddq_s32(d[2], d[3]))
    }
}

/// How near each list's centre is to the query: <A, centre> - |centre|^2 / 2 (larger is nearer),
/// from the centres' int8 codes, four at a time. Nothing else is done per centre: with a list for
/// every 64 rows, ranking them is a sweep of its own.
#[inline(always)]
fn rank_c<const P: usize>(cent: &Level, w: &[i8], scale: f32, out: &mut [f32], sum: &mut Option<&mut check::Sums>) {
    assert!(w.len() == 16 * P && cent.codes.len() == cent.meta.len() * 16 * P && out.len() == cent.meta.len());
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    if out.len() >= 4 {
        // SAFETY: the weights hold 16 P bytes; centres g..g + 4 exist (16 P bytes and four floats each), as do out[g..g + 4].
        unsafe {
            use std::arch::aarch64::*;
            let wv: [int8x16_t; P] = std::array::from_fn(|p| vld1q_s8(w.as_ptr().add(16 * p)));
            let scales = vdupq_n_f32(scale);
            while done < out.len() {
                let g = done.min(out.len() - 4);
                let dots = dots4(cent.codes.as_ptr().add(g * 16 * P), &wv);
                let m = vld4q_f32(cent.meta.as_ptr().add(g).cast());
                vst1q_f32(out.as_mut_ptr().add(g), vsubq_f32(vmulq_f32(scales, vcvtq_f32_s32(dots)), m.3));
                done = g + 4;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    if x86::rank::<P>(x86::isa(), cent, w, scale, out, sum) {
        return;
    }
    for (i, o) in out.iter_mut().enumerate().skip(done) {
        *o = scale * dot(&cent.codes[i * 16 * P..][..16 * P], w) as f32 - cent.meta[i][3];
    }
}

/// With `sum`, the centres' sums (`check::Sums`) are added to it: by the kernel as it reads
/// them where it can, else after.
fn rank(cent: &Level, w: &[i8], scale: f32, out: &mut [f32], sum: Option<&mut check::Sums>) {
    let mut sum = sum;
    rank_any(cent, w, scale, out, &mut sum);
    if let Some(sum) = sum {
        check::add_rows(sum, cent, None, 0..cent.meta.len());
    }
}

fn rank_any(cent: &Level, w: &[i8], scale: f32, out: &mut [f32], sum: &mut Option<&mut check::Sums>) {
    macro_rules! pick {
        ($($pieces:literal)*) => {
            match w.len() / 16 {
                $($pieces => rank_c::<$pieces>(cent, w, scale, out, sum),)*
                p => unreachable!("centres keep at most 128 coordinates, in sixteens, not {p} sixteens"),
            }
        };
    }
    pick!(1 2 3 4 5 6 7 8);
}

/// `rank` for some lists only, wherever their centres lie: each `(_, list)` of `order` is given
/// minus the list's reach (`order` keeps them so: smaller is nearer), the same f32 that `rank`
/// gives it.
fn rank_some(cent: &Level, w: &[i8], scale: f32, order: &mut [(f32, usize)]) {
    let cd = w.len();
    order.iter().for_each(|o| {
        touch(&cent.codes[o.1 * cd..][..cd]);
        touch(std::slice::from_ref(&cent.meta[o.1]));
    });
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! pick {
            ($($pieces:literal)*) => {
                match cd / 16 {
                    $($pieces => if x86::rank_some::<$pieces>(x86::isa(), cent, w, scale, order) { return },)*
                    _ => {}
                }
            };
        }
        pick!(1 2 3 4 5 6 7 8);
    }
    for o in order.iter_mut() {
        o.0 = -(scale * dot(&cent.codes[o.1 * cd..][..cd], w) as f32 - cent.meta[o.1][3]);
    }
}

/// A row's first level, on its own: (ub, known) as `first_level_c` defines them.
#[inline(always)]
fn first_of(l: &Level, q: &QLevel, r: usize, rest: f32) -> (f32, f32) {
    debug_assert!(l.bits == 8, "the first level is int8");
    let ([l1, err, rho, half], codes) = (*l.num(r), l.row(r));
    let known = q.scale * dot(codes, &q.w) as f32;
    let known = if q.fine.is_empty() { known } else { fma(known, q.fine_scale, dot(codes, &q.fine) as f32) };
    let known = fma(fma(known, q.half, l1), q.norm, err);
    (fma(known, rest, rho) - half, known)
}

/// The first level of some rows, wherever they are, in the order given: `each(row, ub, known)`
/// for every one, (ub, known) as `first_of` gives them for `q.rest`. Where written by hand, four
/// rows go at a time, as `first_level` takes them, bit for bit the same. With `sum` (and `at`), the
/// rows' sums (codes and numbers), a stream in the order given whose first row is unit `at`, are
/// added to it: by the kernel as it reads them where it can, else after.
fn first_rows(l: &Level, rows: &[usize], q: &QLevel, each: &mut impl FnMut(usize, f32, f32), sum: Option<(&mut check::Sums, usize)>) {
    let (mut here, mut to) = (check::Sums::default(), None);
    let mut sum = sum.map(|(acc, at)| {
        to = Some((acc, at));
        &mut here
    });
    let mut done = false;
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! pick {
            ($($pieces:literal)*) => {
                match q.w.len() / 16 {
                    $($pieces => done = x86::first_rows::<$pieces>(x86::isa(), l, rows, q, each, &mut sum),)*
                    _ => {}
                }
            };
        }
        pick!(1 2 3 4 5 6 7 8 10 12 16 24);
    }
    if !done {
        for &r in rows {
            let (ub, known) = first_of(l, q, r, q.rest);
            each(r, ub, known);
        }
    }
    if let Some(sum) = sum {
        check::stream(sum, rows.iter().copied(), |r| check::row_spans(l, r, None));
    }
    if let Some((acc, at)) = to {
        acc.join(here.shifted(at as i64));
    }
}

/// The first level of runs of rows, for a width (16 P) known at compile time so the query's
/// weights stay in registers. For each row, `known` = t <w, code> + t/2 l1 + |A_0| err is what of
/// <A, B> is certain so far and `ub` = known + |A_rest| rho - |b|^2/2 is the most that the row can
/// reach; rows with ub >= cut are handed to `keep(row, ub, known)`.
///
/// Where written by hand, four rows go at a time: their dot products are folded into one vector,
/// their four numbers each are loaded as four vectors, and one comparison decides all four, so a
/// row costs little beyond its sixteen-bytes-an-instruction dot product. A run's last few rows
/// are done as its last four, the ones already reported left out.
#[inline(always)]
fn first_level_c<const P: usize>(l: &Level, runs: &[Range<usize>], q: &QLevel, cut: f32, keep: &mut impl FnMut(usize, f32, f32), sum: &mut Option<&mut check::Sums>) {
    assert!(q.w.len() == 16 * P && l.bytes() == 16 * P);
    #[cfg(target_arch = "x86_64")]
    if x86::first_level::<P>(x86::isa(), l, runs, q, cut, keep, sum) {
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    // SAFETY: the weights hold 16 P bytes.
    let (w, scale, half, norm, rest, cuts) = unsafe {
        use std::arch::aarch64::*;
        let w: [int8x16_t; P] = std::array::from_fn(|p| vld1q_s8(q.w.as_ptr().add(16 * p)));
        (w, vdupq_n_f32(q.scale), vdupq_n_f32(q.half), vdupq_n_f32(q.norm), vdupq_n_f32(q.rest), vdupq_n_f32(cut))
    };
    for run in runs {
        assert!(run.start <= run.end && run.end <= l.n);

        #[allow(unused_mut)]
        let mut r = run.start; // rows below r are done
        #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
        // (four rows side by side: rows in records go one at a time below)
        while r < run.end && run.len() >= 4 && q.fine.is_empty() && l.dense_rows() {
            let g = r.min(run.end - 4); // the four rows g..g + 4 are in the run
            // SAFETY: rows g..g + 4 exist: 16 P bytes of codes and four floats each.
            unsafe {
                use std::arch::aarch64::*;
                let dots = dots4(l.codes.as_ptr().add(g * 16 * P), &w);
                let m = vld4q_f32(l.meta.as_ptr().add(g).cast()); // l1, err, rho, |b|^2/2 of the four rows
                let known = vfmaq_f32(vfmaq_f32(vmulq_f32(scale, vcvtq_f32_s32(dots)), half, m.0), norm, m.1);
                let ub = vsubq_f32(vfmaq_f32(known, rest, m.2), m.3);
                if vmaxvq_u32(vcgeq_f32(ub, cuts)) != 0 {
                    let (mut u, mut k) = ([0f32; 4], [0f32; 4]);
                    vst1q_f32(u.as_mut_ptr(), ub);
                    vst1q_f32(k.as_mut_ptr(), known);
                    for i in (r - g..4).filter(|&i| u[i] >= cut) {
                        keep(g + i, u[i], k[i]);
                    }
                }
            }
            r = g + 4;
        }
        for r in r..run.end {
            let (ub, known) = first_of(l, q, r, q.rest);
            if ub >= cut {
                keep(r, ub, known);
            }
        }
    }
}

/// With `sum` (and `at`), the sums of the rows read (their codes and numbers), as a stream in the
/// order of `runs` (`check::stream`) whose first row is unit `at`, are added to it: by the kernel
/// as it reads them where it can, else after.
fn first_level(l: &Level, runs: &[Range<usize>], q: &QLevel, cut: f32, keep: &mut impl FnMut(usize, f32, f32), sum: Option<(&mut check::Sums, usize)>) {
    let (mut here, mut to) = (check::Sums::default(), None);
    let mut sum = sum.map(|(acc, at)| {
        to = Some((acc, at));
        &mut here
    });
    macro_rules! pick {
        ($($pieces:literal)*) => {
            match q.w.len() / 16 {
                $($pieces => first_level_c::<$pieces>(l, runs, q, cut, keep, &mut sum),)*
                p => unreachable!("build refuses a first level of {p} pieces"),
            }
        };
    }
    const _: () = assert!(FIRST_PIECES.len() == 12);
    pick!(1 2 3 4 5 6 7 8 10 12 16 24);
    if let Some(sum) = sum {
        check::stream(sum, runs.iter().flat_map(|r| r.clone()), |r| check::row_spans(l, r, None));
    }
    if let Some((acc, at)) = to {
        acc.join(here.shifted(at as i64));
    }
}

/// The next level, for the rows that outlasted the one before, all at once: each row's `known`
/// grows by this level's part, and the rows still at or above `cut` are kept, in place. One tight
/// loop over the survivors of a list, instead of each survivor walking the levels on its own, is
/// what makes a survivor cheap.
#[inline(always)]
fn next_level_with(l: &Level, q: &QLevel, cut: f32, alive: &mut Vec<(f32, usize, f32)>, dots_of: impl Fn(usize) -> (i32, i32)) {
    let mut kept = 0;
    for i in 0..alive.len() {
        let (_, r, known) = alive[i];
        let (dot, fine) = dots_of(r);
        let (ub, known) = grow(l, q, r, known, dot, fine);
        alive[kept] = (ub, r, known);
        kept += (ub >= cut) as usize; // no branch to mispredict
    }
    alive.truncate(kept);
}

/// A row's (ub, known) once this level is read, from what was known before and its dot products
/// with the weights and with the fine weights (not read if the level has none).
#[inline(always)]
fn grow(l: &Level, q: &QLevel, r: usize, known: f32, dot: i32, fine: i32) -> (f32, f32) {
    let [l1, err, rho, half] = *l.num(r);
    let known = fma(known, q.scale, dot as f32);
    let known = if q.fine.is_empty() { known } else { fma(known, q.fine_scale, fine as f32) };
    let known = fma(fma(known, q.half, l1), q.norm, err);
    (fma(known, q.rest, rho) - half, known)
}

/// `next_level_with` for a width (16 P) known at compile time, the query's weights in registers.
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
fn next_level_c<const P: usize>(l: &Level, q: &QLevel, cut: f32, alive: &mut Vec<(f32, usize, f32)>) {
    #[cfg(miri)]
    use crate::miri::vdotq_s32;
    use std::arch::aarch64::*;
    assert!(q.w.len() == 16 * P && l.bytes() == 16 * P);
    // SAFETY: the weights hold 16 P bytes.
    let w: [int8x16_t; P] = std::array::from_fn(|p| unsafe { vld1q_s8(q.w.as_ptr().add(16 * p)) });
    next_level_with(l, q, cut, alive, |r| {
        assert!(r < l.n);
        // (one dot product: `next_level` sends a level with fine weights elsewhere)
        // SAFETY: the codes hold 16 P bytes for each of the level's rows, and r is one of them.
        unsafe {
            let row = l.codes.as_ptr().add(r * l.stride);
            let (mut s0, mut s1) = (vdupq_n_s32(0), vdupq_n_s32(0));
            for p in (0..P).step_by(2) {
                s0 = vdotq_s32(s0, vld1q_s8(row.add(16 * p)), w[p]);
                if p + 1 < P {
                    s1 = vdotq_s32(s1, vld1q_s8(row.add(16 * p + 16)), w[p + 1]);
                }
            }
            (vaddvq_s32(vaddq_s32(s0, s1)), 0)
        }
    });
}

/// The widths (16 P coordinates) of the later levels the kernels read (`next_level`).
const NEXT_PIECES: [usize; 13] = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32];

/// With `sum` (and `at`), the sums of the rows read (codes and numbers; not the last level's,
/// which has ids too), a stream in the order `alive` has them first whose first row is unit `at`,
/// are added to it: by the kernel as it reads them where it can, else before.
fn next_level(l: &Level, q: &QLevel, cut: f32, alive: &mut Vec<(f32, usize, f32)>, sum: Option<(&mut check::Sums, usize)>) {
    let (mut here, mut to) = (check::Sums::default(), None);
    let mut sum = sum.map(|(acc, at)| {
        to = Some((acc, at));
        &mut here
    });
    // (where no kernel will add them: added first, from the rows as they stand)
    #[cfg(target_arch = "x86_64")]
    let kernel_adds = x86::isa() == x86::Isa::Vnni && (l.hi - l.lo) % 16 == 0 && NEXT_PIECES.contains(&((l.hi - l.lo) / 16)) && !(l.bits == 4 && (l.hi - l.lo) / 16 % 2 != 0);
    #[cfg(not(target_arch = "x86_64"))]
    let kernel_adds = false;
    if !kernel_adds {
        if let Some(sum) = sum.take() {
            check::stream(sum, alive.iter().map(|a| a.1), |r| check::row_spans(l, r, None));
        }
    }
    'read: {
        #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
        if q.fine.is_empty() && l.bits == 8 {
            macro_rules! pick {
                ($($pieces:literal)*) => {
                    match (l.hi - l.lo) / 16 {
                        $($pieces => { next_level_c::<$pieces>(l, q, cut, alive); break 'read },)*
                        _ => {}
                    }
                };
            }
            pick!(1 2 3 4 5 6 7 8 10 12 16 24 32);
        }
        #[cfg(target_arch = "x86_64")]
        {
            macro_rules! pick {
                ($($pieces:literal)*) => {
                    match (l.hi - l.lo) / 16 {
                        $($pieces => if x86::next_level::<$pieces>(x86::isa(), l, q, cut, alive, &mut sum) { break 'read },)*
                        _ => {}
                    }
                };
            }
            const _: () = assert!(NEXT_PIECES.len() == 13 && NEXT_PIECES[12] == 32);
            pick!(1 2 3 4 5 6 7 8 10 12 16 24 32);
        }
        next_level_with(l, q, cut, alive, |r| level_dots(l, q, r));
    }
    debug_assert!(sum.is_none(), "the kernel adds the sums");
    if let Some((acc, at)) = to {
        acc.join(here.shifted(at as i64));
    }
}

/// `next_level` for rows whose lists weigh the unread part at their own `rest` (`leaning`; their
/// sets of the query's levels differ from `q` in nothing else): read at the largest, `most`, then
/// each row cut at its own, `rest_of(r)`. A row's ub, known + rest rho - |b|^2/2, only grows with
/// `rest`, so this keeps the rows, in the order and to the bits, that reading each with its own
/// set does, at the speed of one set.
fn next_level_leaning(l: &Level, q: &QLevel, most: f32, rest_of: impl Fn(usize) -> f32, cut: f32, alive: &mut Vec<(f32, usize, f32)>, sum: Option<(&mut check::Sums, usize)>) {
    let mut q = q.clone();
    q.rest = most;
    next_level(l, &q, cut, alive, sum);
    alive.retain_mut(|a| {
        let [_, _, rho, half] = *l.num(a.1);
        a.0 = fma(a.2, rest_of(a.1), rho) - half;
        a.0 >= cut
    });
}

/// <A, centre> and |centre|^2 over some coordinates of a list's centre, from its codes, the
/// query's weights (`weights`: its coordinates times the steps) and the steps squared; eight
/// running sums of each, in one register each where written by hand (`x86::along_centre`, the
/// same f32s).
fn along_centre(codes: &[i8], w: &[f32], s2: &[f32]) -> (f32, f32) {
    let whole = codes.len() / 8 * 8;
    let plain = || {
        let (mut a, mut c) = ([0f32; 8], [0f32; 8]);
        for ((x, w), s2) in codes[..whole].chunks_exact(8).zip(w.chunks_exact(8)).zip(s2.chunks_exact(8)) {
            for k in 0..8 {
                let x = x[k] as f32;
                a[k] += x * w[k];
                c[k] += x * x * s2[k];
            }
        }
        (a, c)
    };
    #[cfg(target_arch = "x86_64")]
    let (mut a, mut c) = x86::along_centre(x86::isa(), &codes[..whole], &w[..whole], &s2[..whole]).unwrap_or_else(plain);
    #[cfg(not(target_arch = "x86_64"))]
    let (mut a, mut c) = plain();
    for ((&x, &w), &s2) in codes[whole..].iter().zip(&w[whole..]).zip(&s2[whole..]) {
        a[0] += x as f32 * w;
        c[0] += x as f32 * x as f32 * s2;
    }
    (a.iter().sum(), c.iter().sum())
}

/// Hands `advise` (`Scratch::advise`) a level's row, its codes and its numbers: what the search
/// reads of the row next.
fn advise_row(l: &Level, r: usize, advise: fn(&[u8])) {
    advise(crate::build::bytes_of(l.row(r)));
    advise(crate::build::bytes_of(std::slice::from_ref(l.num(r))));
}

/// Asks for the cache line at `at` into the first-level cache, or the second (`FAR`). (Miri runs
/// no assembly: under it, nothing is asked.)
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn prfm<const FAR: bool>(at: *const u8) {
    #[cfg(not(miri))]
    // SAFETY: prfm only hints; it reads nothing and cannot fault.
    unsafe {
        if FAR {
            std::arch::asm!("prfm pldl2keep, [{0}]", in(reg) at, options(nostack, preserves_flags, readonly));
        } else {
            std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) at, options(nostack, preserves_flags, readonly));
        }
    }
    #[cfg(miri)]
    let _ = at;
}

/// Asks for the cache lines of a level's row before they are needed.
#[inline(always)]
fn prefetch(l: &Level, r: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        let w = l.bytes();
        let (c, m) = (l.row(r).as_ptr(), l.num(r) as *const [f32; 4]);
        let mut o = 0;
        while o < w {
            // SAFETY: o is below the row's bytes.
            prfm::<false>(unsafe { c.add(o) }.cast());
            o += 64;
        }
        prfm::<false>(m.cast());
    }
    #[cfg(target_arch = "x86_64")]
    {
        let w = l.bytes();
        let (c, m) = (l.row(r).as_ptr(), l.num(r));
        (0..w).step_by(64).for_each(|o| x86::prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(c.wrapping_add(o).cast()));
        x86::prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>((m as *const [f32; 4]).cast());
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = (l, r);
}

/// Asks for the cache line at `at` before it is needed (it need not be readable).
#[inline(always)]
fn prefetch_bytes(at: *const u8) {
    #[cfg(target_arch = "aarch64")]
    prfm::<false>(at);
    #[cfg(target_arch = "x86_64")]
    x86::prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(at);
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = at;
}

/// Asks for a run of rows of a level, a cache line at a time, into the second-level cache: what
/// a sweep of them will read. (Asking for the head of each run and leaving the rest to the
/// machine's own read-ahead was measured too: a third of the gain. Runs of 64 rows are too short
/// for it to catch on.)
#[inline(always)]
fn prefetch_rows(l: &Level, rows: Range<usize>) {
    if l.dense_rows() {
        let w = l.bytes();
        prefetch_span(&l.codes[rows.start * w..rows.end * w]);
        prefetch_span(&l.meta[rows]);
    } else {
        // (rows in records: each row's numbers and codes of this level, not the whole records)
        rows.for_each(|r| {
            prefetch_span(l.row(r));
            prefetch_span(std::slice::from_ref(l.num(r)));
        });
    }
}

/// The segment's rows a search may return.
#[derive(Clone, Copy)]
enum Only<'a> {
    All,
    /// Those whose bits are set.
    Bits(&'a [u64]),
    /// These, ascending.
    Rows(&'a [u32]),
}

impl<'a> Only<'a> {
    fn bits(include: Option<&'a [u64]>) -> Only<'a> {
        include.map_or(Only::All, Only::Bits)
    }

    /// The rows of a segment of `n`, ascending, as `out`.
    fn places(self, n: usize, out: &mut Vec<usize>) {
        out.clear();
        match self {
            Only::All => out.extend(0..n),
            Only::Bits(bits) => push_set(bits, 0, n, out),
            Only::Rows(rows) => out.extend(rows.iter().map(|&r| r as usize)),
        }
    }
}

/// The bits set among the first `rows` of `bits`.
fn ones_below(bits: &[u64], rows: usize) -> usize {
    let words = rows / 64;
    bits[..words].iter().map(|w| w.count_ones() as usize).sum::<usize>() + if rows % 64 == 0 { 0 } else { (bits[words] & (u64::MAX >> (64 - rows % 64))).count_ones() as usize }
}

/// The rows lo..hi whose bits are set, in order, onto `out`. The words between the first and the
/// last go 8 at a time, and 8 with no bit set are passed over at once: under a filter that keeps
/// one row in 10,000 nearly every word is empty, and a pass over 1M rows' bits a word at a time
/// took 12% of a search in Postgres (57 µs). At one row in 100 nearly every 8 words hold a row, and
/// the test of the 8 is one more instruction for each 8.
#[inline]
fn push_set(bits: &[u64], lo: usize, hi: usize, out: &mut Vec<usize>) {
    if lo >= hi {
        return;
    }
    let (first, last) = (lo / 64, (hi - 1) / 64);
    let edge = |w: usize| {
        let mut word = bits[w];
        if w == first {
            word &= u64::MAX << (lo % 64);
        }
        if w == last {
            word &= u64::MAX >> (63 - (hi - 1) % 64);
        }
        word
    };
    push_word(out, first * 64, edge(first));
    if last == first {
        return;
    }
    let inner = &bits[first + 1..last];
    let mut chunks = inner.chunks_exact(8);
    let mut at = (first + 1) * 64;
    for chunk in &mut chunks {
        if chunk.iter().fold(0, |a, &w| a | w) != 0 {
            for (i, &word) in chunk.iter().enumerate() {
                push_word(out, at + i * 64, word);
            }
        }
        at += 8 * 64;
    }
    for &word in chunks.remainder() {
        push_word(out, at, word);
        at += 64;
    }
    push_word(out, last * 64, edge(last));
}

/// The rows `at + i` for each bit i set in `word`, in order, onto `out`. (Two are written whatever
/// the word holds, and as many kept as it holds: under a sparse filter a word holds none or one as
/// a rule, which a loop's branch would guess wrong about as often as not. At one row in 100, a
/// pass over 1M rows' bits took 107 µs a row at a time.)
#[inline(always)]
fn push_word(out: &mut Vec<usize>, at: usize, word: u64) {
    out.reserve(2);
    let (len, ones) = (out.len(), word.count_ones() as usize);
    let rest = word & word.wrapping_sub(1);
    // SAFETY: room for two more was reserved; only those written are kept (`ones` of them, if 2 or fewer).
    unsafe {
        let p = out.as_mut_ptr().add(len);
        p.write(at + word.trailing_zeros() as usize);
        p.add(1).write(at + rest.trailing_zeros() as usize);
        out.set_len(len + ones.min(2));
    }
    let mut rest = rest & rest.wrapping_sub(1);
    while rest != 0 {
        out.push(at + rest.trailing_zeros() as usize);
        rest &= rest - 1;
    }
}

/// The first row at or after `from` and before `end` whose bit is set, if any.
#[inline(always)]
fn next_set(bits: &[u64], from: usize, end: usize) -> Option<usize> {
    let mut r = from;
    while r < end {
        let word = bits[r / 64] >> (r % 64);
        if word != 0 {
            let at = r + word.trailing_zeros() as usize;
            return (at < end).then_some(at);
        }
        r = (r / 64 + 1) * 64;
    }
    None
}

/// The list that holds row `r` (rows of list i are off[i]..off[i + 1]; r is below the last), when
/// it is `from` or after: found by steps that double from `from`, then by halving the last step,
/// so a walk through rows in order costs the log of the lists it passes from one row to the next,
/// not their number.
fn list_of(off: &[u64], from: usize, r: usize) -> usize {
    let (r, last) = (r as u64, off.len() - 2);
    if off[from + 1] > r {
        return from;
    }
    // (off[lo + 1] <= r throughout: the list is past lo)
    let (mut lo, mut step) = (from, 1);
    loop {
        let hi = (lo + step).min(last);
        if hi == last || off[hi + 1] > r {
            // the first of lo + 1..=hi whose rows end past r
            return lo + 1 + off[lo + 2..hi + 2].partition_point(|&end| end <= r);
        }
        (lo, step) = (hi, 2 * step);
    }
}

/// Asks for what a slice holds, a cache line at a time, into the second-level cache.
#[inline(always)]
fn prefetch_span<T>(span: &[T]) {
    #[cfg(target_arch = "aarch64")]
    {
        // (The step past the last one wraps rather than `add`s: it can land beyond the end of the
        // allocation.)
        let (mut at, end) = (span.as_ptr().cast::<u8>(), span.as_ptr_range().end.cast::<u8>());
        while at < end {
            prfm::<true>(at);
            at = at.wrapping_add(64);
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let at = span.as_ptr().cast::<u8>();
        (0..size_of_val(span)).step_by(64).for_each(|o| x86::prefetch::<{ std::arch::x86_64::_MM_HINT_T1 }>(at.wrapping_add(o)));
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = span;
}

impl Segment<'_> {
    /// Encodes one more row the way the build encoded the segment's: its int8 codes and numbers in
    /// the segment's basis (computed in f64, rounded the safe way), and the list whose centre is
    /// nearest. `None` for a row the bounds cannot cover (not finite, zero under cosine, or more
    /// than 1e12 from the mean).
    ///
    /// It checks nothing it reads (the mean, the steps, the basis, the centres), even in a segment
    /// with read checks: a host that must not encode from damaged bytes calls `check_model` first,
    /// whose cost is the model's, not the rows'.
    pub fn encode(&self, vector: &[f32]) -> Option<Encoded> {
        let (norm2, a) = self.centred(vector)?;
        // Rotated in f32, as a query is (the build's f64 would cost an insert twenty times this). What
        // that rounding can move the rotated row by is added to each level's error and tail norm, so
        // the stored numbers still bound the row from the right side.
        let y = rotate(self.basis, &a);
        // the nearest centre, ranked as a search ranks them
        let (route, t) = self.route(&y);
        let list = self.nearest_list(&route, t);
        Some(self.encoded(&y, norm2, list))
    }

    /// `encode` for each of several rows, each encoded the same, bit for bit: the basis is read
    /// once for all of them (where `encode` reads it whole for each row), and so are the centres'
    /// leading coordinates (`Lead`). For a host adding many rows at once (a COPY, an INSERT ...
    /// SELECT): on Cohere's 1M rows at 768 dimensions, a row of 32 at a time took a third of
    /// the time of one row alone. Like `encode`, it checks nothing it reads (`check_model`).
    pub fn encode_many(&self, vectors: &[&[f32]]) -> Vec<Option<Encoded>> {
        let centred: Vec<Option<(f64, Vec<f32>)>> = vectors.iter().map(|v| self.centred(v)).collect();
        let rows: Vec<&[f32]> = centred.iter().flatten().map(|(_, a)| &a[..]).collect();
        let ys = rotate_many(self.basis, &rows);
        let routes: Vec<(Vec<i8>, f32)> = ys.iter().map(|y| self.route(y)).collect();
        let lists = self.nearest_lists(&routes);
        let mut done = ys.iter().zip(lists).zip(centred.iter().flatten()).map(|((y, list), &(norm2, _))| self.encoded(y, norm2, list));
        centred.iter().map(|c| c.as_ref().and_then(|_| done.next())).collect()
    }

    /// A row less the mean (scaled to length 1 first under cosine), in f32, and its squared norm
    /// (from f64); `None` for a row the bounds cannot cover (`encode`).
    fn centred(&self, vector: &[f32]) -> Option<(f64, Vec<f32>)> {
        assert_eq!(vector.len(), self.d, "row dimension");
        let scale = match self.metric {
            Metric::L2 => 1.0,
            Metric::Cosine => 1.0 / vector.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt(),
        };
        let a: Vec<f64> = vector.iter().zip(self.mean).map(|(&x, &m)| x as f64 * scale - m as f64).collect();
        let norm2: f64 = a.iter().map(|v| v * v).sum();
        if !(scale.is_finite() && norm2.is_finite() && norm2.sqrt() <= 1e12) {
            return None;
        }
        Some((norm2, a.iter().map(|&v| v as f32).collect()))
    }

    /// The rest of `encode`, from the rotated row: its codes and numbers, and its sketch about the
    /// centre of the list it is filed under.
    fn encoded(&self, y: &[f64], norm2: f64, list: u32) -> Encoded {
        let (relative, absolute) = rotation_error(self.d, y.len(), self.kappa);
        let moved = relative * norm2.sqrt() + absolute;
        let widths: Vec<usize> = self.levels.iter().map(|l| l.hi - l.lo).collect();
        let bits: Vec<usize> = self.levels.iter().map(|l| l.bits).collect();
        let (mut codes, mut numbers) = (vec![0i8; y.len()], vec![0f32; 3 * widths.len() + 1]);
        crate::build::encode(y, norm2, self.kappa, moved, self.step, &widths, &bits, &mut codes, &mut numbers);
        for level in numbers[..3 * widths.len()].chunks_exact_mut(3) {
            (level[1], level[2]) = ((level[1] as f64 + moved) as f32, (level[2] as f64 + moved) as f32);
            (level[1], level[2]) = (level[1].next_up(), level[2].next_up());
        }
        // its sketch, about its list's centre as the scan decodes it (from the f32 rotation: a sketch
        // only ever decides what a search that guesses reads first)
        let (mut sketch, mut sketch_numbers) = (Vec::new(), [0f32; 4]);
        if let Some(s) = &self.sketch {
            let l = list as usize;
            let centre: Vec<f32> = self.cent.codes[l * self.cd..][..self.cd].iter().zip(self.step).map(|(&c, &st)| c as f32 * st).collect();
            sketch = vec![0u8; s.dims / 8];
            sketch_numbers = crate::build::sketch(y, norm2, self.kappa, &centre, self.cent.meta[l][3], s.dims, &mut sketch);
        }
        Encoded { list, norm: ((norm2.sqrt() * (1.0 + 1e-12)) as f32).next_up(), codes, numbers, sketch, sketch_numbers }
    }

    /// A rotated row's leading coordinates as `rank` takes a query's: int8 weights and their scale.
    fn route(&self, y: &[f64]) -> (Vec<i8>, f32) {
        let lead: Vec<f64> = y[..self.cd].iter().zip(self.step).map(|(&v, &s)| v * s as f64).collect();
        let t = (lead.iter().fold(0f64, |m, x| m.max(x.abs())) / 127.0).max(1e-300);
        (lead.iter().map(|x| (x / t).round() as i8).collect(), t as f32)
    }

    /// The list whose centre `rank` puts first for `w` at `scale` (the last of equals): from
    /// `Lead` where this machine has its kernel and the segment enough lists, else every centre
    /// ranked whole.
    fn nearest_list(&self, w: &[i8], scale: f32) -> u32 {
        #[cfg(target_arch = "x86_64")]
        if let Some(lead) = self.lead.get_or_init(|| Lead::of(self)).as_ref() {
            return lead.nearest(self, w, scale);
        }
        self.nearest_whole(w, scale)
    }

    /// `nearest_list` for each of several routes.
    fn nearest_lists(&self, routes: &[(Vec<i8>, f32)]) -> Vec<u32> {
        #[cfg(target_arch = "x86_64")]
        if let Some(lead) = self.lead.get_or_init(|| Lead::of(self)).as_ref() {
            return lead.nearest_many(self, routes);
        }
        routes.iter().map(|(w, scale)| self.nearest_whole(w, *scale)).collect()
    }

    /// `nearest_list` from every centre ranked whole.
    fn nearest_whole(&self, w: &[i8], scale: f32) -> u32 {
        let mut reach = vec![0f32; self.lists()];
        rank(&self.cent, w, scale, &mut reach, None);
        (0..reach.len()).max_by(|&a, &b| reach[a].partial_cmp(&reach[b]).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(0) as u32
    }

    /// The rows of the `probes` nearest lists that may be among the query's `k` nearest: every row
    /// whose lower bound is at or below the k-th smallest upper bound, nearest lower bound first.
    /// With `probes` covering every list (0 means all), the true `k` nearest are among them.
    ///
    /// Asking again with a larger `k` returns a superset in which the new rows all come after the
    /// old ones, so a host can keep reading in order.
    ///
    /// If any row was ruled out, one of them comes last, with the k-th upper bound as its lower
    /// bound (it is at least that far) and no upper bound. A host that reads rows in order until a
    /// lower bound reaches its k-th exact distance needs such a row to know it can stop.
    ///
    /// `include`, if given, has a bit per row in the segment's row order (the order of `ids()`):
    /// only rows whose bit is set are considered, so the result is the top k of those rows. Where
    /// it keeps few rows (fewer than one in eight), a search of some lists may read every row it
    /// keeps instead, where that is less work than ranking the lists (`Scratch::read_every_kept`):
    /// it then answers as a search of that many lists would, from every kept row.
    pub fn search(&self, query: &[f32], k: usize, probes: usize, tol: Tolerance, include: Option<&[u64]>, scratch: &mut Scratch) -> Vec<Hit> {
        self.search_with(query, k, probes, tol, include, 1.0, scratch)
    }

    /// `search`, weighing the part of each row not yet read at `tail` times its worst case (on
    /// the first level, halfway from there to 1: `levels_tail`), and with the hedge `tail` names
    /// (`Tail`; an `f64` is a share with the default hedge). A share of 1.0 proves. Less is a
    /// calibrated estimate for approximate search: a row can be dismissed that a proof would keep
    /// (when its unread part is more aligned with the query's than that), and the bounds of the
    /// rows returned are still true bounds (save for the f16 copy of the basis such a search
    /// rotates with, whose rounding they hold at six standard deviations: see the module's notes).
    /// Both go toward 1 as more of the lists are read
    /// (`Tail`): a search of every list proves whatever the tail.
    #[allow(clippy::too_many_arguments)]
    pub fn search_with(&self, query: &[f32], k: usize, probes: usize, tol: Tolerance, include: Option<&[u64]>, tail: impl Into<Tail>, scratch: &mut Scratch) -> Vec<Hit> {
        self.scan(query, k, probes, tol, Only::bits(include), tail.into().sane(), None, &[], scratch)
    }

    /// `search_with` over the segment's rows and rows added since (`also`: the rows, and optionally a
    /// bit per added row in their own order to restrict the search to). An added row is read as
    /// any other: it is filed under one of the segment's lists and bounded by the same proof.
    #[allow(clippy::too_many_arguments)]
    pub fn search_also(&self, query: &[f32], k: usize, probes: usize, tol: Tolerance, include: Option<&[u64]>, tail: impl Into<Tail>, also: &[(&Extra, Option<&[u64]>)], scratch: &mut Scratch) -> Vec<Hit> {
        self.scan(query, k, probes, tol, Only::bits(include), tail.into().sane(), None, also, scratch)
    }

    /// `search_also` over the segment's rows `rows` alone (their places in it, ascending, each
    /// once), where the host has them as a list: the same search, and the same rows, as with their
    /// bits, without a pass over the bits of every row (three of them, with the host's own: 10% of
    /// a search for a tenant of 1,000 rows among 1M in Postgres). A search that goes through the
    /// lists (`probes` below the lists, and `rows` too many to read them all) makes the bits here.
    ///
    /// # Panics
    /// If `rows` do not ascend, or name a row the segment does not have.
    #[allow(clippy::too_many_arguments)]
    pub fn search_rows(&self, query: &[f32], k: usize, probes: usize, tol: Tolerance, rows: &[u32], tail: impl Into<Tail>, also: &[(&Extra, Option<&[u64]>)], scratch: &mut Scratch) -> Vec<Hit> {
        assert!(rows.windows(2).all(|w| w[0] < w[1]) && rows.last().is_none_or(|&r| (r as usize) < self.n), "rows of this segment, ascending");
        self.scan(query, k, probes, tol, Only::Rows(rows), tail.into().sane(), None, also, scratch)
    }

    /// `within` over the segment's rows and rows added since.
    pub fn within_also(&self, query: &[f32], radius2: f64, tol: Tolerance, include: Option<&[u64]>, also: &[(&Extra, Option<&[u64]>)], scratch: &mut Scratch) -> Vec<Hit> {
        self.scan(query, usize::MAX, 0, tol, Only::bits(include), 1.0.into(), Some(radius2), also, scratch)
    }

    /// Every row that may be within `radius2` (a squared distance) of the query: all rows whose
    /// lower bound is at or below it, nearest lower bound first. A row whose upper bound is at or
    /// below `radius2` too is certainly inside; the host scores the others. Every list is read and
    /// every dismissal is a proof, so no row inside is missed.
    pub fn within(&self, query: &[f32], radius2: f64, tol: Tolerance, include: Option<&[u64]>, scratch: &mut Scratch) -> Vec<Hit> {
        self.scan(query, usize::MAX, 0, tol, Only::bits(include), 1.0.into(), Some(radius2), &[], scratch)
    }

    /// The basis's f16 copy (`HalfBasis`), made the first time a search asks for it; `None` where
    /// no kernel reads one (there the f32 basis is used, and nothing is made).
    fn half_basis(&self) -> Option<&HalfBasis> {
        #[cfg(target_arch = "x86_64")]
        if x86::has_rotate_half(x86::isa()) {
            // (made from the stored basis once, checked then: a damaged basis makes none, and the
            // search rotates with the stored one, which it checks as it reads it)
            return self.half.get_or_init(|| self.checks.as_ref().is_none_or(|c| check::crc(&[self.slot_bytes(check::BASIS)]) as u64 == c.small[check::BASIS]).then(|| HalfBasis::of(self.basis, self.d)).flatten()).as_ref();
        }
        None
    }

    /// The basis's int16 copy (`ShortBasis`), if the segment keeps one (`MAGIC_10`), a kernel
    /// reads it, and this process checked it once where its pages cannot change
    /// (`trust_short_basis`); `None` otherwise (there the f32 basis is used, and checked as before).
    fn short_basis(&self) -> Option<&ShortBasis<'_>> {
        if rotates_short() && self.short_trusted() {
            return self.short.as_ref();
        }
        None
    }

    /// What rotating with the int16 copy adds, for a look from outside: (its proved |E|, what f32
    /// rounding is charged (`rotation_error`), kappa), the first two as shares of |a|. `None` for a
    /// segment that keeps no copy.
    #[doc(hidden)]
    pub fn short_basis_error(&self) -> Option<(f64, f64, f64)> {
        let error = self.short.as_ref()?.error;
        Some((error, rotation_error(self.d, self.basis.len() / self.d, self.kappa).0, self.kappa))
    }

    /// The share of the lists with rows (the segment's, or rows added since) that a search of
    /// `probes` lists reads: 1 for all of them (0 is all).
    fn read_share(&self, probes: usize, also: &[(&Extra, Option<&[u64]>)]) -> f64 {
        let lists = self.lists();
        if probes == 0 || probes >= lists {
            return 1.0;
        }
        let empty = self.empty.iter().filter(|&&list| also.iter().all(|(extra, _)| extra.off[list as usize] == extra.off[list as usize + 1])).count();
        (probes as f64 / (lists - empty).max(1) as f64).min(1.0)
    }

    /// The scan behind both: the k nearest (the bar is the k-th upper bound found so far), or, with
    /// `radius`, everything within it (the bar is fixed from the start). With read checks, what
    /// it reads is checked as it is read (`Guard`); on damage it returns nothing and says so in
    /// `scratch.damage`.
    #[allow(clippy::too_many_arguments)]
    fn scan(&self, query: &[f32], k: usize, probes: usize, tol: Tolerance, only: Only, tail: Tail, radius: Option<f64>, also: &[(&Extra, Option<&[u64]>)], scratch: &mut Scratch) -> Vec<Hit> {
        scratch.damage = None;
        let guard = Guard::new(self, also);
        // (the offsets of rows added since, read from bytes: whole, before any is read)
        let hits = if guard.added_section(SLOT_OFF) { self.scan_checked(query, k, probes, tol, only, tail, radius, also, scratch, &guard) } else { Vec::new() };
        scratch.checked += guard.bytes.get();
        // (a search of every list under a sparse filter is a scan of its own, with its own guard)
        scratch.damage = scratch.damage.or(guard.damage.get());
        if scratch.damage.is_some() {
            return Vec::new();
        }
        hits
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_checked(&self, query: &[f32], k: usize, probes: usize, tol: Tolerance, only: Only, tail: Tail, radius: Option<f64>, also: &[(&Extra, Option<&[u64]>)], scratch: &mut Scratch, checks: &Guard) -> Vec<Hit> {
        let mut order = std::mem::take(&mut scratch.order);
        order.clear();
        let hits = self.scan_checked_in(&mut order, query, k, probes, tol, only, tail, radius, also, scratch, checks);
        // (a search made within this one, `scan` of every list, may have left its own there)
        if order.capacity() >= scratch.order.capacity() {
            order.clear();
            scratch.order = order;
        }
        hits
    }

    /// `scan_checked`, with the buffer for the lists it reads.
    #[allow(clippy::too_many_arguments)]
    fn scan_checked_in(&self, order: &mut Vec<(f32, usize)>, query: &[f32], k: usize, probes: usize, tol: Tolerance, only: Only, tail: Tail, radius: Option<f64>, also: &[(&Extra, Option<&[u64]>)], scratch: &mut Scratch, checks: &Guard) -> Vec<Hit> {
        scratch.used_some = false; // (until it is known which lists it reads: `lists_used`)
        scratch.every_kept = false;
        let asked = tail;
        let Tail { share: tail, hedge, half_basis, short_basis } = tail;
        // The largest |row - mean| among everything read: the built rows' and the added rows'.
        let bmax = also.iter().fold(self.bmax, |m, (extra, _)| m.max(extra.bmax));
        for (extra, bits) in also {
            assert!(extra.off.len() == self.off.len() && bits.is_none_or(|b| b.len() * 64 >= extra.ids.len()), "added rows of this segment, one bit each");
        }
        if let Only::Bits(bits) = only {
            assert!(bits.len() * 64 >= self.n, "one bit per row");
        }
        // A search of some lists goes from its shortcut toward the proof as the share of the lists
        // it reads grows: by the cube of that share, of the way from `tail` and `hedge` to 1, so
        // that a search of every list with rows proves and one of nearly every list nearly does.
        // Whatever stalls a shortcut (an unread part more aligned with the query than `tail`
        // allows, codes wrong by more than the hedge keeps) then gives way as lists are added: on
        // 20,000 rows in 40 clusters tight enough that a row's neighbours differ by less than its
        // codes do, recall at tail 0.5 stalled at 0.37 even at hedge 1, and with this reached 0.90
        // at 256 of 312 lists. (By the square, it cost Cohere's 1M rows in 3,903 lists 30% more
        // rows past their sketches at 1,024 lists, for no recall; by the cube 7%.) What stalled
        // there was the unread part, which in tight clusters points along the query's: the lists'
        // centres now say so (`leaning`), and recall is the proof's from 16 lists.
        let read = self.read_share(probes, also);
        let (tail, hedge) = if tail < 1.0 && radius.is_none() {
            let toward = |x: f64| if read >= 1.0 { 1.0 } else { x + (1.0 - x) * read.powi(3) };
            (toward(tail), toward(hedge))
        } else {
            (tail, hedge)
        };
        // When few rows are included, score them one at a time instead of whole lists. (And the
        // segment's rows a filter keeps: not its bits past the last row, which name none.)
        let (sparse, kept_rows) = match only {
            Only::All => (false, self.n),
            Only::Rows(rows) => (rows.len() * 8 < self.n, rows.len()),
            Only::Bits(bits) => {
                let all: usize = bits.iter().map(|w| w.count_ones() as usize).sum();
                let words = self.n.div_ceil(64);
                let past = bits[words..].iter().map(|w| w.count_ones() as usize).sum::<usize>() + if self.n % 64 == 0 { 0 } else { (bits[words - 1] >> (self.n % 64)).count_ones() as usize };
                (all * 8 < self.n, all - past)
            }
        };
        assert_eq!(query.len(), self.d, "query dimension");
        let d = self.d;
        if k == 0 {
            return Vec::new();
        }
        // a = query - mean in f64; A = basis a in f32 (the rotation is most of what a query costs
        // before it reads a row, and f32 halves it; the guard below pays for the rounding).
        let scale = match self.metric {
            Metric::L2 => 1.0,
            Metric::Cosine => 1.0 / query.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt().max(f64::MIN_POSITIVE),
        };
        // (the sections every search reads whole: the mean and the steps here, the centres below)
        if !checks.small(check::MEAN) || !checks.small(check::STEP) {
            return Vec::new();
        }
        let a: Vec<f64> = query.iter().zip(self.mean).map(|(&x, &m)| x as f64 * scale - m as f64).collect();
        let an2: f64 = a.iter().map(|v| v * v).sum();
        let a32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
        // A query this far away (|a| of 1e30; the guard below is on |a| bmax, which rows close to
        // their mean keep small) overflows f32 where the f32 basis's proofs do not: in the int16
        // copy's sums, codes up to 32,767 times |a| before a row's scale (every row was lost, by
        // proofs too: red team round 39, B1), and in the numbers a guess weighs. So it proves, and
        // rotates with the f32 basis.
        let far = !(an2.sqrt() < 1e30);
        let (tail, hedge) = if far { (1.0, 1.0) } else { (tail, hedge) };
        // A search that need not prove (`tail` below 1 still, after `read`; no radius) rotates with
        // the basis's f16 copy where the machine has a kernel for it (`HalfBasis`: half the bytes),
        // with its `sigma` and `column` (both 0 for the f32 basis, which every proof uses, and
        // with it what the search owes as it always was).
        // Otherwise, if asked, with the int16 copy (`ShortBasis`), with `short`, its proved |E|
        // (0 for the others).
        let approximate = half_basis && tail < 1.0 && radius.is_none();
        let (rot, sigma, column, short) = match approximate.then(|| self.half_basis()).flatten().and_then(|h| Some((h.rotate(&a32)?, h.sigma, h.column))) {
            Some((rot, sigma, column)) => (rot, sigma, column, 0.0),
            None => match (short_basis && !far).then(|| self.short_basis()).flatten().and_then(|s| Some((s.rotate(&a32)?, s.error))) {
                Some((rot, error)) => (rot, 0.0, 0.0, error),
                None => match checks.rotated(&a32) {
                    Some(rotated) => (rotated, 0.0, 0.0, 0.0),
                    None => return Vec::new(),
                },
            },
        };
        let weights: Vec<f64> = rot.iter().zip(self.step).map(|(&y, &s)| y * s as f64).collect();
        let weights32: Vec<f32> = weights.iter().map(|&w| w as f32).collect(); // unrounded, for the last pass
        // What a row's codes got wrong is, coordinate by coordinate, a rounding to its step: about
        // uniform, independent, and as large as the step allows. Its part of <A, B> then has a
        // variance of sum (A_i step_i)^2 / 12 against |error|^2 of about sum step_i^2 / 12: per
        // level, |error|^2 times this ratio (only the basis's real rows: the padding past d has no
        // coordinates). A search that need not prove reads its bounds with it (`spread` below).
        let real = d.min(self.step.len());
        let noise: Vec<f64> = if tail < 1.0 && radius.is_none() {
            self.levels.iter().map(|l| {
                let hi = l.hi.min(real).max(l.lo);
                let steps: f64 = self.step[l.lo..hi].iter().map(|&s| s as f64 * s as f64).sum();
                if steps > 0.0 { weights[l.lo..hi].iter().map(|w| w * w).sum::<f64>() / steps } else { 0.0 }
            }).collect()
        } else {
            Vec::new()
        };
        let up = |x: f64| (x as f32).next_up();
        let norm = |s: &[f64]| s.iter().map(|v| v * v).sum::<f64>().sqrt();
        // What of the query the coded coordinates do not account for, |a_out|^2 at most
        // (`build::uncoded`: the rotation above was done in f32, so by `rotation_error` less is
        // counted as seen), and with it the length of the query past a coordinate, coded or not.
        // (Rotated with the f16 copy, the f32 sums owe what they did: its rows are no longer than
        // the f32 basis's by more than 2^-11, which the 1.01 in `rotation_error` covers. Its own
        // rounding moves A by |E a|, whose square has a mean of at most `column`^2 |a|^2; its
        // coordinates are independent, each with a deviation of at most `sigma` |a|, so |E a| is
        // past column |a| + HALF_DEVIATIONS sigma |a| with odds of e^-18 at most.)
        let (rot_rel, rot_abs) = rotation_error(d, self.basis.len() / d, self.kappa);
        let moved = if sigma > 0.0 { rot_rel * an2.sqrt() + rot_abs + (column + HALF_DEVIATIONS * sigma) * an2.sqrt() } else { rot_rel * an2.sqrt() + rot_abs };
        // (Rotated with the int16 copy, its sums owe what f32's do, on rows within 1e-3 of the f32
        // basis's (the 1.01 covers it), and A is moved by |E a| <= short |a| more.)
        let moved = moved + short * an2.sqrt() * (1.0 + 1e-9);
        let out2 = crate::build::uncoded(&rot, an2, self.kappa, moved);
        let past = |from: usize| (rot[from..].iter().map(|v| v * v).sum::<f64>() + out2).sqrt();
        let ql: Vec<QLevel> = self
            .levels
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let (w, scale, fine, fine_scale, half) = int8_weights(&weights[l.lo..l.hi]);
                let (bias, fine_bias) = (nibble_bias(&w), nibble_bias(&fine));
                QLevel { w, scale, fine, fine_scale, bias, fine_bias, half, norm: up(norm(&rot[l.lo..l.hi])), rest: up(levels_tail(tail, i) * past(l.hi)), proof: up(past(l.hi)), precise: sum_error((l.hi - l.lo) / 16 + 17) * (1.0 + self.kappa) * 1.01 }
            })
            .collect();
        // Whether this search leans (`leaning`, and below), and |A| past each level, coded or not,
        // if it does (what `leaning` weighs)
        let leans = tail < 1.0 && radius.is_none() && self.cd >= self.step.len();
        let unread: Vec<f64> = if leans { self.levels.iter().map(|l| past(l.hi)).collect() } else { Vec::new() };
        // The rows' sketches are read first by a search that is allowed to guess, in builds with
        // a kernel for them (a row at a time, the sweep costs more than the first level it saves).
        let sketch = self.sketch.as_ref().filter(|s| sketch_kernel(s.dims) && tail < 1.0 && radius.is_none() && !sparse).map(|s| {
            let dims = s.dims;
            let spans: Vec<f64> = rot[..dims].chunks_exact(4).map(|g| g.iter().map(|v| v.abs()).sum()).collect();
            let unit = (spans.iter().fold(0f64, |m, &x| m.max(x)) * 2.0 / 127.0).max(1e-300);
            let tables = rot[..dims].chunks_exact(4).zip(&spans).map(|(g, span)| std::array::from_fn(|m| (((0..4).map(|b| if m >> b & 1 == 1 { g[b] } else { -g[b] }).sum::<f64>() + span) / unit).round() as u8)).collect();
            let [kappa, base, eps, rho] = s.units.map(|x| x as f64);
            (s, QSketch { tables, lift: (kappa * unit) as f32, drop: (kappa * spans.iter().sum::<f64>()) as f32, base: base as f32, eps: (SKETCH_DEVIATIONS * tail * eps) as f32, mid: (SKETCH_MEAN * tail * past(dims) * rho) as f32, wide: (SKETCH_DEVIATIONS * tail * SKETCH_SPREAD * past(dims) * rho) as f32, head2: rot[..dims].iter().map(|v| v * v).sum::<f64>() as f32 })
        });
        // What the bounds owe to arithmetic: the basis not being exactly orthonormal, the rotation
        // being done in f32 (<A, B> is off by at most |error in A| bmax), and a few f32 operations
        // on numbers no larger than |a| bmax + bmax^2.
        // (and the f64 arithmetic at the scale of |a|^2: a = query - mean rounded, |a|^2 a rounded sum
        // of d squares, and the bounds' and the bar's sums of terms up to |a|^2 + |b|^2 + 2 |a| |b|)
        // Rotated with the f16 copy, also HALF_DEVIATIONS standard deviations of <E a, y>, a row's
        // part of its rounding: sigma |a| |y| at most, and |y| <= sqrt(1 + kappa) bmax.
        let guard = (2.0 * self.kappa * (1.0 + self.kappa) + rot_rel) * an2.sqrt() * bmax + rot_abs * bmax + 1e-5 * (an2.sqrt() * bmax + bmax * bmax) + (d as f64 + 8.0) * f64::EPSILON * (an2 + bmax * bmax) + f64::MIN_POSITIVE;
        let guard = if sigma > 0.0 { guard + HALF_DEVIATIONS * sigma * (1.0 + self.kappa).sqrt() * an2.sqrt() * bmax } else { guard };
        // Rotated with the int16 copy, <E a, y> at most: short |a| |y|, |y| <= sqrt(1 + kappa) bmax.
        let guard = guard + short * (1.0 + 1e-9) * (1.0 + self.kappa).sqrt() * an2.sqrt() * bmax;
        // (and the variance of that part of a row's <A, y>, per unit of |y|^2, for `spread`)
        let basis_var = sigma * sigma * (1.0 + self.kappa) * an2;
        let bounder = Bounder { weights32: &weights32, ql: &ql, guard, bmax, out2, an2, tol };
        if !(an2.sqrt() * bmax < 1e30) {
            // Too far (or not finite) for f32 bounds to mean anything: rule nothing out.
            let all = |ids: &[u64], bits: Option<&[u64]>| -> Vec<Hit> {
                (0..ids.len()).filter(|&r| bits.is_none_or(|b| b[r / 64] >> (r % 64) & 1 == 1)).map(|r| Hit { id: ids[r], lower: 0.0, upper: f64::INFINITY }).collect()
            };
            if !checks.small(check::IDS) || !checks.added_section(SLOT_IDS) {
                return Vec::new();
            }
            let mut hits = match only {
                Only::All => all(self.ids, None),
                Only::Bits(bits) => all(self.ids, Some(bits)),
                Only::Rows(rows) => rows.iter().map(|&r| Hit { id: self.ids[r as usize], lower: 0.0, upper: f64::INFINITY }).collect(),
            };
            also.iter().for_each(|&(extra, bits)| hits.extend(all(&extra.ids, bits)));
            return hits;
        }
        // A search of every list under a sparse filter, for the k nearest: the rows it keeps, not
        // the lists (`scan_kept`).
        let fits = self.n <= u32::MAX as usize && also.iter().all(|(extra, _)| extra.rows() <= u32::MAX as usize);
        if kept_path() && sparse && fits && radius.is_none() && (probes == 0 || probes >= self.lists()) {
            only.places(self.n, &mut scratch.held);
            return self.scan_kept(k, None, also, &bounder, None, scratch, checks);
        }

        // A search of some lists under a sparse filter reads the kept rows of the lists it reads,
        // and finds those lists by ranking every centre. Where the filter keeps few rows, reading
        // every kept row is less work than that (`reads_every_kept`): the search then does so, with
        // the bar and tail of a search of `probes` lists (its rows' bounds hold as such a search's
        // do; with tail 1 it is the search of every list). It reads no centre and no offsets, and
        // names no lists (`lists_used`, as any search under a filter). Not where the host asks for
        // the rows ahead (`advise`: its segment is not all in memory, and every row read may be a
        // wait on the disk), nor where the lists would have been read otherwise (`leans`, copies).
        if kept_path() && sparse && fits && radius.is_none() && !leans && self.copies.ids.is_empty() && probes > 0 && probes < self.lists() && scratch.advise.is_none() {
            let also_kept: usize = also.iter().map(|&(extra, bits)| bits.map_or(extra.rows(), |b| ones_below(b, extra.rows()))).sum();
            if reads_every_kept(kept_rows + also_kept, read, probes, self.n, self.lists()) {
                scratch.every_kept = true;
                let narrowing = (tail < 1.0).then_some(Narrow { noise: &noise, hedge, basis_var });
                only.places(self.n, &mut scratch.held);
                return self.scan_kept(k, None, also, &bounder, narrowing.as_ref(), scratch, checks);
            }
        }
        // (from here on the lists are read, and which of a list's rows are kept is asked of bits)
        let made;
        let include = match only {
            Only::All => None,
            Only::Bits(bits) => Some(bits),
            Only::Rows(rows) => {
                let mut bits = vec![0u64; self.n.div_ceil(64)];
                rows.iter().for_each(|&r| bits[r as usize / 64] |= 1 << (r % 64));
                made = bits;
                Some(&made[..])
            }
        };

        // The centres, which the lists are ranked by; and under a filter, the lists' offsets and the
        // copies' (read for many lists at once below).
        // (with sums, as they are ranked, where all of them are)
        if radius.is_none() && !checks.sums() && (!checks.small(check::CENT_CODES) || !checks.small(check::CENT_META)) {
            return Vec::new();
        }
        // (the copies' offsets and rows only where there are copies: with none they are never read)
        let copied = !self.copies.ids.is_empty();
        if include.is_some() && (!checks.small(check::OFF) || (copied && (!checks.small(check::COPY_OFF) || !checks.small(check::COPY_SRC)))) {
            return Vec::new();
        }
        let lists = self.lists();
        let Scratch { alive, rows: included, picked, held, holders, swept, outlasted, finished, passed, past, seen, reach, keys, advise, used, used_some, asked: asked_for, rest, .. } = scratch;
        // Rank the lists. Their centres are kept as rows keep their first level, so this is the same
        // sweep: the weights of the leading coordinates as int8, one dot product a centre, and
        // |centre|^2 / 2 - <A, centre> orders them by distance. (Rounding only reorders near-ties.)
        let lead = &weights[..self.cd];
        let t = (lead.iter().fold(0f64, |m, x| m.max(x.abs())) / 127.0).max(1e-300);
        let route: Vec<i8> = lead.iter().map(|x| (x / t).round() as i8).collect();
        let mut probes = if probes == 0 { lists } else { probes.min(lists) };
        // (a search of every list under a sparse filter: see below)
        let every = sparse && probes == lists;
        let nearer = |a: &(f32, usize), b: &(f32, usize)| a.partial_cmp(b).unwrap();
        order.reserve(if every { 0 } else { 2 * probes + 8 });
        (included.clear(), picked.clear(), held.clear(), holders.clear());
        if every {
            // Under a sparse filter, a search of every list need read only the lists that hold a row
            // it keeps (of the segment's, or of those added since), and need rank only those: a
            // list that holds none changes nothing when it is read, as an empty one changes nothing.
            // (Cohere's 1M rows lie in 15,625 lists; a filter that keeps one row in 10,000 keeps 100
            // rows in about 100 of them. Ranking every centre, sorting the nearest eighth of them,
            // and going through every list for the few rows it holds were most of such a search. On
            // 1M synthetic rows of 768 dimensions in 15,714 lists (`examples/sparsebench.rs`), such a
            // search took 1.11 ms and now takes 89 µs; at one row in 1,000, 1.49 ms and 0.42 ms.)
            // The rows are found in one pass over the bits, in the order they are stored, and their
            // lists by walking the lists' bounds forward from one row's list to the next's
            // (`list_of`). The seeds (below) are then the nearest few of those lists, where they
            // were those of them among the nearest few of all. The rows the proof needs come back
            // whatever the order; on the tests' segments the rows with bounds came back the same,
            // bit for bit, and only the closing row was at times another row ruled out (the first
            // met, met in another order).
            let bits = include.unwrap();
            for (at, &word) in bits[..self.n.div_ceil(64)].iter().enumerate() {
                // (bits past the last row name no row)
                let mut word = if (at + 1) * 64 > self.n { word & (u64::MAX >> ((at + 1) * 64 - self.n)) } else { word };
                while word != 0 {
                    held.push(at * 64 + word.trailing_zeros() as usize);
                    word &= word - 1;
                }
            }
            let mut list = 0;
            for (i, &r) in held.iter().enumerate() {
                if i == 0 || r as u64 >= self.off[list + 1] {
                    list = list_of(self.off, list, r);
                    holders.push((list, i));
                }
            }
            if also.is_empty() {
                order.extend(holders.iter().map(|&(list, _)| (0.0, list)));
            } else {
                // (and each list that holds a row added since that is kept: every one that holds
                // such a row, for rows given without bits)
                let mut all: Vec<usize> = holders.iter().map(|h| h.0).collect();
                for &(extra, bits) in also {
                    let (mut r, mut list, rows) = (0, 0, extra.ids.len());
                    while let Some(at) = match bits {
                        None => (r < rows).then_some(r),
                        Some(bits) => next_set(bits, r, rows),
                    } {
                        list = list_of(&extra.off, list, at);
                        all.push(list);
                        r = extra.off[list + 1] as usize;
                    }
                }
                all.sort_unstable();
                all.dedup();
                order.extend(all.iter().map(|&list| (0.0, list)));
            }
            if radius.is_none() {
                if checks.sums() && order.len() * RANK_ALL >= lists {
                    // The centres' sums are of all of them, so a search with sums reads every centre
                    // to check them: where the lists to rank are many, every centre is ranked by the
                    // kernel that adds the sums as it reads (one pass, as a search of some lists
                    // makes), and the lists take the same numbers `rank_some` gives them.
                    reach.resize(lists, 0.0);
                    touch(self.cent.codes);
                    touch(self.cent.meta);
                    let mut lanes = checks.lanes(0);
                    rank(&self.cent, &route, t as f32, reach, lanes.as_mut());
                    if lanes.is_some_and(|l| !checks.centres(&l)) {
                        return Vec::new();
                    }
                    order.iter_mut().for_each(|o| o.0 = -reach[o.1]);
                } else {
                    if checks.sums() && !checks.small(check::CENT_CODES) {
                        return Vec::new();
                    }
                    rank_some(&self.cent, &route, t as f32, order);
                }
                if order.iter().any(|o| o.0.is_nan()) {
                    order.iter_mut().for_each(|o| o.0 = 0.0); // a score that is not a number: no ranking (as below)
                }
            }
        } else if radius.is_some() {
            order.extend((0..lists).map(|list| (0.0, list))); // every list, as stored: there is nothing to rank for
        } else {
            reach.resize(lists, 0.0);
            touch(self.cent.codes);
            touch(self.cent.meta);
            let mut lanes = checks.lanes(0);
            rank(&self.cent, &route, t as f32, reach, lanes.as_mut());
            if lanes.is_some_and(|l| !checks.centres(&l)) {
                return Vec::new();
            }
            // A list with no rows to read is ranked past every other: `probes` counts lists that
            // hold rows. (Otherwise a query far from the data, nearest to centres no row chose,
            // reads nothing: on 16k rows in 250 lists, 111 of them empty, up to 62 lists did.)
            // Only when some lists are left unread: a search of every list reads them all anyway,
            // and its seeds (the nearest few lists, read first to set the bar) stay as they were,
            // empty or not, so it returns the same rows and bounds, bit for bit, as it always did.
            if probes < lists {
                for &list in &self.empty {
                    let list = list as usize;
                    if also.iter().all(|(extra, _)| extra.off[list] == extra.off[list + 1]) {
                        reach[list] = f32::NEG_INFINITY;
                    }
                }
            }
            // The lists to read are those that reach as far as the `probes`-th does: found by
            // selecting on the bare numbers, then one pass.
            let mut select = |every: usize, rank: usize| {
                keys.clear();
                keys.extend(reach.iter().step_by(every).map(|&x| key(x)));
                let rank = rank.min(keys.len() - 1);
                let least = *keys.select_nth_unstable_by(rank, |a, b| b.cmp(a)).1;
                f32::from_bits((least ^ ((least >> 31) & 0x7fff_ffff)) as u32) // the float the key came from
            };
            // (every centre is written where the next kept one goes and the place moves on only if
            // it is kept: no branch to mispredict over 15,623 centres of which a tenth are kept)
            let pass = |least: f32, order: &mut Vec<(f32, usize)>| {
                order.clear();
                order.reserve(lists + 1);
                let mut kept = 0;
                for (list, &x) in reach.iter().enumerate() {
                    // SAFETY: kept <= list < lists, within the capacity reserved; set_len covers only what was written.
                    unsafe { order.as_mut_ptr().add(kept).write((-x, list)) };
                    kept += (x >= least) as usize;
                }
                unsafe { order.set_len(kept) };
            };
            // With many lists, a cut from one centre in eight first, set half again as deep as it
            // needs to be: selecting among all of them costs as much as ranking them did. The exact
            // cut is made below among the few that pass; if too few pass (a sample can be unlucky),
            // the cut is made the plain way.
            let sampled = lists >= 4096 && probes * 4 <= lists;
            pass(if probes == lists { f32::NEG_INFINITY } else if sampled { select(8, probes * 3 / 16 + 8) } else { select(1, probes - 1) }, order);
            if sampled && order.len() < probes {
                pass(select(1, probes - 1), order);
            }
            if order.len() < probes {
                // a score that is not a number: no ranking, and every list is still read
                order.clear();
                order.extend((0..lists).map(|list| (0.0, list)));
            }
        }
        // `order` is in the order the lists are stored, and stays so: nothing is gained by ranking
        // lists that will all be read, lists stored side by side become one run, and memory is
        // fastest read straight through. So the cuts below are found by selecting on bare keys and
        // made in a pass each, and nothing but the nearest few lists is ever sorted.
        let mut nth = |order: &[(f32, usize)], rank: usize| {
            keys.clear();
            keys.extend(order.iter().map(|o| key(o.0)));
            *keys.select_nth_unstable(rank).1
        };
        if order.len() > probes {
            let edge = nth(order, probes - 1);
            let mut spare = order.iter().filter(|o| key(o.0) <= edge).count() - probes; // ties at the edge
            order.retain(|o| key(o.0) < edge || (key(o.0) == edge && (spare == 0 || { spare -= 1; false })));
        }
        // Under a filter, the lists nearest the query may hold fewer of the rows it keeps than lists
        // hold on average: the filter keeps a topic far from the query, or a tenant whose rows lie
        // elsewhere. The nearest kept rows then lie past the `probes` nearest lists, and a search
        // of those finds few of them (Cohere 1M in 100 topics, queries of other topics, a filter
        // that keeps one far topic: 0.34 of the true 10 with `probes` set for 0.9). So the search
        // reads on, nearest list first, until the lists it reads hold as many kept rows as a
        // filter that kept rows at random would leave in the `probes` nearest: their rows times
        // the share of all rows kept (by their own sizes, not the average list's, so that a query
        // whose nearest lists are small is not taken for one far from its filter). Where they hold
        // that many already (a filter of the query's own topic, or of rows at random), it reads
        // the `probes` lists it did before. (The rows' second copies and rows added since are not
        // counted.)
        // Reading on is not enough where the kept rows lie far from the query: the centres then
        // rank their lists poorly (there, 0.57 of the true 10, and 0.98 only from half the lists).
        // So under a sparse filter, where the nearest lists hold fewer of the kept rows than that
        // by more than chance explains (three standard deviations of the count), the search reads
        // every list instead: the kept rows one at a time, at most one row in eight, and a proof.
        // (The lists' ranking is then done twice.) A filter that keeps rows at random does so in
        // about one search in 700.
        // (a search that reads the rows the filter keeps of its lists, not the lists, `scan_kept`:
        // under a sparse filter, where no list leans and rows have no second copies. Its rows are
        // found here, as they are counted.)
        let rows_first = kept_path() && sparse && !every && radius.is_none() && !leans && self.copies.ids.is_empty() && self.n <= u32::MAX as usize && also.iter().all(|(extra, _)| extra.rows() <= u32::MAX as usize);
        if let Some(bits) = include.filter(|_| !every && radius.is_none() && probes < lists) {
            let ones = |lo: usize, hi: usize| -> usize {
                if lo >= hi {
                    return 0;
                }
                let (first, last) = (lo / 64, (hi - 1) / 64);
                let mask = |w: usize| {
                    let low = if w == first { u64::MAX << (lo % 64) } else { u64::MAX };
                    let high = if w == last { u64::MAX >> (63 - (hi - 1) % 64) } else { u64::MAX };
                    low & high
                };
                (first..=last).map(|w| (bits[w] & mask(w)).count_ones() as usize).sum()
            };
            // (a list's kept rows: counted, or found and counted)
            held.clear();
            let mut held_by = |list: usize| -> usize {
                let rows = self.off[list] as usize..self.off[list + 1] as usize;
                if rows_first {
                    let before = held.len();
                    push_set(bits, rows.start, rows.end, held);
                    held.len() - before
                } else {
                    ones(rows.start, rows.end)
                }
            };
            let in_lists: usize = order.iter().map(|o| (self.off[o.1 + 1] - self.off[o.1]) as usize).sum();
            let want = (in_lists as f64 * kept_rows as f64 / self.n.max(1) as f64).ceil() as usize;
            let have: usize = order.iter().map(|o| held_by(o.1)).sum();
            if sparse && (have as f64) < want as f64 - 3.0 * (want as f64).sqrt() {
                // (with no read-ahead: a search of every list under a sparse filter reads a row
                // or two of a list, as the kernel asks for them itself)
                let advise = scratch.advise.take();
                let hits = self.scan(query, k, 0, tol, only, asked, radius, also, scratch);
                scratch.advise = advise;
                return hits;
            }
            if have < want {
                // The lists past those asked for, nearest first, in batches that double (a
                // selection, not a sort of every list), to the one that brings the kept rows to
                // `want`; every list read is at least as near. (The first batch is small: a
                // filter that keeps rows at random falls short by a few dozen rows.)
                asked_for.clear();
                asked_for.resize(lists, false);
                order.iter().for_each(|o| asked_for[o.1] = true);
                rest.clear();
                rest.reserve(lists);
                // (every list is written where the next one past goes, and the place moves on only
                // if it is one: as `pass` does)
                let mut beyond = 0;
                for (list, &x) in reach.iter().enumerate() {
                    // SAFETY: beyond <= list < lists, within the capacity reserved; set_len covers only what was written.
                    unsafe { rest.as_mut_ptr().add(beyond).write((x, list)) };
                    beyond += (x > f32::NEG_INFINITY && !asked_for[list]) as usize;
                }
                unsafe { rest.set_len(beyond) };
                let (mut sum, mut edge, mut upto) = (have, f32::NEG_INFINITY, rest.len());
                let (mut start, mut batch) = (0, READ_ON_FIRST);
                while start < rest.len() {
                    let end = (start + batch).min(rest.len());
                    if end < rest.len() {
                        rest[start..].select_nth_unstable_by_key(end - start - 1, |h| std::cmp::Reverse(key(h.0)));
                    }
                    rest[start..end].sort_unstable_by_key(|h| std::cmp::Reverse(key(h.0)));
                    if let Some(at) = rest[start..end].iter().position(|h| {
                        sum += held_by(h.1);
                        sum >= want
                    }) {
                        (edge, upto) = (rest[start + at].0, start + at + 1);
                        break;
                    }
                    (start, batch) = (end, batch.saturating_mul(2));
                }
                if rows_first {
                    // (and the lists past that one as near as it, which are read too)
                    for i in upto..rest.len() {
                        if rest[i].0 >= edge {
                            held_by(rest[i].1);
                        }
                    }
                }
                // (every list is written where the next one read goes, and the place moves on only
                // if it is read: as `pass` does)
                order.clear();
                order.reserve(lists + 1);
                let mut read = 0;
                for (list, &x) in reach.iter().enumerate() {
                    // SAFETY: read <= list < lists, within the capacity reserved; set_len covers only what was written.
                    unsafe { order.as_mut_ptr().add(read).write((-x, list)) };
                    read += (x >= edge && x > f32::NEG_INFINITY) as usize;
                }
                unsafe { order.set_len(read) };
                probes = order.len();
            }
        }
        if include.is_some() && rows_first {
            let narrowing = (tail < 1.0).then_some(Narrow { noise: &noise, hedge, basis_var });
            // (the rows of the lists it reads were found above)
            return self.scan_kept(k, Some(&order[..]), also, &bounder, narrowing.as_ref(), scratch, checks);
        }
        // The nearest few lists go first, nearest first: they set the bar. (`probes` stays the lists
        // asked for, all of them or fewer: what `every` lists, the lists that hold rows to read, is
        // not a search of some lists.)
        let to_read = order.len();
        // (the lists it reads, all of them, and those it passed over as empty, for
        // `Scratch::lists_used`: only a sparse filter's search leaves any out below, and a search
        // under a sparse filter names none)
        if !sparse && radius.is_none() && to_read < lists {
            used.clear();
            used.extend(order.iter().map(|o| o.1 as u32));
            used.extend(self.empty.iter().filter(|&&list| also.iter().all(|(extra, _)| extra.off[list as usize] == extra.off[list as usize + 1])));
            *used_some = true;
        }
        let seeds = if radius.is_some() { 0 } else { (to_read / SEED_SHARE).max(8).min(to_read) };
        let mut seeded = 0; // (the lists that go first: more than `seeds` where some tie at the edge)
        if seeds > 0 {
            let edge = if seeds < to_read { nth(order, seeds - 1) } else { i32::MAX };
            let mut first: Vec<(f32, usize)> = Vec::with_capacity(seeds + 8);
            order.retain(|o| key(o.0) > edge || { first.push(*o); false });
            first.sort_unstable_by(nearer);
            seeded = first.len();
            order.splice(0..0, first);
        }

        // The lists whose centres lean a level's share toward the proof (`leaning`), and the shares
        // their rows are weighed at: `rest` per level as `ql` has it but for those. Only near the
        // query: the lists to be read are walked nearest first until `LEAN_QUIET` in a row do not
        // lean (by at least `LEAN_FROM`), and none past those is asked. In tight clusters the lists
        // of the query's own come first and all lean; elsewhere a centre is a cache line the scan
        // would not read, a list's few rows cost little more, and finding out for every list cost
        // more than it changed (Cohere's 768 dimensions cut to 384: 1.0 to 1.6 times f7d1000's
        // time; lists of two rows: 5 times).
        // And only where the centres keep every coded coordinate (rows of `KM_DIMS`, 128, or fewer):
        // past the first level their part is then all of the unread part, not a slice of it. Every
        // set leaning found more on had 32 to 96 dimensions; at 384 (Cohere's 768 cut to 384,
        // power_d384, tight_d384) it found nothing more and cost 2 to 5 % at 16 to 32 lists. Where
        // the centres keep fewer, the search is f7d1000's, with nothing weighed.
        let nl = self.levels.len();
        let leaning_levels: Vec<usize> = if leans { (0..nl).filter(|&i| self.levels[i].hi < self.cd).collect() } else { Vec::new() };
        // (per place in `order` up to `near`, the list's row of `lean_rests`, if it leans)
        let (mut lean_of, mut lean_rests, mut near) = (Vec::<u32>::new(), Vec::<f32>::new(), 0);
        if let Some(&first) = leaning_levels.first() {
            // (past the first leaning level: the query's weight on each coordinate, its part of
            // <A, centre> per unit of code, and the coordinate's step squared; where each leaning
            // level's coordinates end, and cd; per leaning level, from there on)
            let (cd, lo) = (self.cd, self.levels[first].hi);
            let wq: Vec<f32> = weights[lo..cd].iter().map(|&w| w as f32).collect();
            let s2: Vec<f32> = self.step[lo..cd].iter().map(|&s| s * s).collect();
            let ends: Vec<usize> = leaning_levels.iter().map(|&i| self.levels[i].hi - lo).chain([cd - lo]).collect();
            let mut parts = vec![(0f32, 0f32); leaning_levels.len()];
            let centre_of = |list: usize| &self.cent.codes[list * cd + lo..(list + 1) * cd];
            // (whether the list at `at` in `order` leans: its row of `lean_rests`, and whether it
            // leans by LEAN_FROM at some level)
            let mut weigh = |at: usize, lean_rests: &mut Vec<f32>| -> (u32, bool) {
                let codes = centre_of(order[at].1);
                // <A, centre> and |centre|^2 past each level, as the scan decodes the centre
                let (mut along, mut centre) = (0f32, 0f32);
                for j in (0..parts.len()).rev() {
                    let span = ends[j]..ends[j + 1];
                    let (a, c) = along_centre(&codes[span.clone()], &wq[span.clone()], &s2[span]);
                    (along, centre) = (along + a, centre + c);
                    parts[j] = (along, centre);
                }
                let (mut own, mut strong) = (u32::MAX, false);
                for (&i, &(along, centre)) in leaning_levels.iter().zip(&parts) {
                    // (cos >= LEAN_FROM, found without a root)
                    let (along, centre, share) = (along as f64, centre as f64, levels_tail(tail, i));
                    if along > 0.0 && along * along >= LEAN_FROM * LEAN_FROM * unread[i] * unread[i] * centre && unread[i] > 0.0 && centre > 0.0 {
                        strong = true;
                        let s = leaning(share, along / (unread[i] * centre.sqrt()));
                        if s > share {
                            if own == u32::MAX {
                                own = (lean_rests.len() / nl) as u32;
                                lean_rests.extend(ql.iter().map(|q| q.rest));
                            }
                            lean_rests[own as usize * nl + i] = up(s * unread[i]);
                        }
                    }
                }
                (own, strong)
            };
            // The seeds first, nearest first, as `order` has them.
            order.iter().take(LEAN_QUIET).for_each(|&(_, list)| prefetch_span(centre_of(list)));
            let mut quiet = 0;
            while near < seeds && quiet < LEAN_QUIET {
                if let Some(&(_, ahead)) = order.get(near + LEAN_QUIET) {
                    prefetch_span(centre_of(ahead));
                }
                let (own, strong) = weigh(near, &mut lean_rests);
                lean_of.push(own);
                quiet = if strong { 0 } else { quiet + 1 };
                near += 1;
            }
            if near == seeds && seeds < order.len() && quiet < LEAN_QUIET {
                // Past them `order` is in the order the lists are stored: on from there nearest first,
                // a few dozen lists at a time, found by selecting (as many lists of one tight cluster
                // as there are seeds, or more, all lean).
                lean_of.resize(order.len(), u32::MAX);
                let mut rest: Vec<(i32, u32)> = (seeds..order.len()).map(|at| (key(order[at].0), at as u32)).collect();
                let mut from = 0;
                while from < rest.len() && quiet < LEAN_QUIET {
                    let chunk = &mut rest[from..];
                    let take = chunk.len().min(4 * LEAN_QUIET);
                    if take < chunk.len() {
                        chunk.select_nth_unstable(take - 1);
                    }
                    let chunk = &mut chunk[..take];
                    chunk.sort_unstable();
                    chunk.iter().take(LEAN_QUIET).for_each(|&(_, at)| prefetch_span(centre_of(order[at as usize].1)));
                    for i in 0..take {
                        if let Some(&(_, ahead)) = chunk.get(i + LEAN_QUIET) {
                            prefetch_span(centre_of(order[ahead as usize].1));
                        }
                        let at = chunk[i].1 as usize;
                        let (own, strong) = weigh(at, &mut lean_rests);
                        lean_of[at] = own;
                        quiet = if strong { 0 } else { quiet + 1 };
                        if quiet == LEAN_QUIET {
                            break;
                        }
                    }
                    from += take;
                }
                near = order.len();
            }
            if lean_rests.is_empty() {
                near = 0; // (none leans: the search is the plain one)
            }
        }

        // Under a sparse filter, the rows it keeps of every list to be read, found before any is
        // read, so that each row can be asked for well before it is scored, lists ahead: a list
        // holds a handful of them at one row in ten and mostly none at one in a hundred, so asking
        // within a list asks too late or not at all. (Only the segment's own rows: see below.)
        if sparse {
            picked.push(0);
            if every {
                // (found above, in the order they are stored: here in the order their lists are
                // read, the seeds' found by halving, the rest's in turn, as they are stored too)
                let mut at = 0;
                for (place, &(_, list)) in order.iter().enumerate() {
                    let i = if place < seeded {
                        holders.binary_search_by_key(&list, |h| h.0).ok()
                    } else {
                        while at < holders.len() && holders[at].0 < list {
                            at += 1;
                        }
                        holders.get(at).is_some_and(|h| h.0 == list).then_some(at)
                    };
                    if let Some(i) = i {
                        included.extend_from_slice(&held[holders[i].1..holders.get(i + 1).map_or(held.len(), |h| h.1)]);
                    }
                    picked.push(included.len());
                }
            } else {
                // A search of some lists: they are the nearest `probes`, whether they hold rows it
                // keeps or not, so that it reads what it read before. Those that hold none, nor a
                // copy of one nor an added row that is kept, change nothing when read: they are
                // left out of `order` here (and of the walk of the leaning lists, which they took
                // part in), so the lists that are read are read in the same order and weighed the
                // same. (Going through each in turn cost as much as ranking every centre.)
                let bits = include.unwrap();
                let bit = |r: usize| bits[r / 64] >> (r % 64) & 1 == 1;
                let copies = &self.copies;
                let (mut kept, mut kept_near) = (0, 0);
                for place in 0..order.len() {
                    let list = order[place].1;
                    let (mut r, end) = (self.off[list] as usize, self.off[list + 1] as usize);
                    while let Some(at) = next_set(bits, r, end) {
                        included.push(at);
                        r = at + 1;
                    }
                    let holds = included.len() > picked[picked.len() - 1]
                        || (copied && (copies.off[list] as usize..copies.off[list + 1] as usize).any(|c| bit(copies.src[c] as usize)))
                        || also.iter().any(|&(extra, bits)| {
                            let rows = extra.off[list] as usize..extra.off[list + 1] as usize;
                            bits.map_or(!rows.is_empty(), |bits| next_set(bits, rows.start, rows.end).is_some())
                        });
                    if holds {
                        order[kept] = order[place];
                        if place < near {
                            lean_of[kept] = lean_of[place];
                            kept_near += 1;
                        }
                        kept += 1;
                        picked.push(included.len());
                    }
                }
                order.truncate(kept);
                lean_of.truncate(kept_near);
                near = kept_near;
            }
            included.iter().take(SPARSE_AHEAD).for_each(|&r| {
                prefetch(&self.levels[0], r);
                checks.prefetch(0, self.levels.len(), 0, r); // (and its stored sums, as the batches ask for theirs)
            });
        }
        let deep = near > 0 && leaning_levels.last().is_some_and(|&i| i > 0); // (whether a level past the first can lean)
        // (per batch, its leaning lists, as their place in `order` and their set of the query's
        // levels in `lq`, whose rows are read with it in their batch as before; per store, the rows
        // of those lists and their set)
        let (mut lq, mut batch_lean, mut bent) = (Vec::<Vec<QLevel>>::new(), Vec::<(usize, usize)>::new(), Vec::<(Range<usize>, usize)>::new());

        let mut heap: BinaryHeap<Kept> = BinaryHeap::with_capacity(if radius.is_some() { 0 } else { k + 1 });
        let mut found: Vec<Hit> = Vec::new();
        // Where rows are read from: the segment's arrays, then the added rows' (same lists, same layout).
        let extra_levels: Vec<Vec<Level>> = also.iter().map(|(extra, _)| extra.levels(self)).collect();
        // In between, when only some lists are read, the second copies of rows: under other lists
        // than their own, so a row is met in whichever of its two is read. (They share the rows'
        // bits, by way of the row each is a copy of. A search of every list meets every row anyway.)
        type Store<'s> = (&'s [Level<'s>], &'s [u64], &'s [u64], Option<&'s [u64]>, Option<&'s [u32]>);
        let second = (probes < lists && radius.is_none() && !self.copies.ids.is_empty()).then_some(&self.copies);
        let mut stores: Vec<Option<Store>> = vec![Some((&self.levels, self.off, self.ids, include, None)), second.map(|c| (&c.levels[..], c.off, c.ids, include, Some(c.src)))];
        stores.extend(also.iter().zip(&extra_levels).map(|(&(extra, bits), levels)| Some((&levels[..], &extra.off[..], &extra.ids[..], bits, None))));
        let mut beyond: Option<(usize, usize)> = None; // a (store, row) that was ruled out with proof (at `tail` 1.0, every dismissal is one)
        // A row is dropped when (its upper bound on <A, B>) - |b|^2/2 is below the bar.
        // (The k-th upper bound is on the host's value; a true distance must clear it by the tolerance.)
        let bar_at = |limit: f64| ((an2 - (limit + tol.absolute) / (1.0 - tol.relative)) / 2.0 - guard) as f32;
        let bar = |heap: &BinaryHeap<Kept>| match (radius, heap.peek()) {
            (Some(r2), _) => bar_at(r2),
            (None, Some(kth)) if heap.len() == k => bar_at(kth.0),
            _ => f32::NEG_INFINITY,
        };
        let set = |heap: &BinaryHeap<Kept>| radius.is_some() || heap.len() == k; // is there a bar yet?
        // A search that may drop rows without proof sets its bar by the k-th of the found rows'
        // upper bounds narrowed to halfway from the hedge to 1 around their centre (`tops`), not by
        // the k-th upper bound itself: the truth sits near the centre, and the hedge drops the
        // rows that only the outer part of a bound would let in anyway. Measured on Cohere's 10M
        // rows (300 queries), at hedges 0.25 / 0.4 / 0.5 it finds the same neighbours at 16 to
        // 2,048 lists as the k-th upper bound, and 18-22% fewer rows pass their sketch (a fifth of
        // the bytes a slow query reads); narrowed to 0.6 at 0.25 it loses one neighbour in 3,000.
        // (A row's own share, `spread`, can be more than the hedge.)
        let narrow = radius.is_none() && tail < 1.0;
        let mut tops: BinaryHeap<Kept> = BinaryHeap::new();
        let mut shares: Vec<f64> = Vec::new(); // with `narrow`, each found row's (`found`'s order)
        let mut cut = bar(&heap); // recomputed when the heap changes, not at every use (it divides)
        // A row's bounds from every level, with unrounded weights: (lower, upper) on its squared distance.
        let bounds = |levels: &[Level], r: usize| -> (f64, f64) { bounder.of(levels, r) };
        // The share of a row's bounds a search that need not prove keeps: the hedge, or SPREAD
        // standard deviations of what its codes got wrong (`noise`), if that is more. The bounds
        // charge that error at its worst, |A_level| |error|: in many dimensions far more than it
        // ever comes to (on Cohere's embeddings two deviations are a twentieth of the half-width,
        // and the hedge rules), in a few, or when one coordinate carries most of the query, much
        // of it (two deviations are all of it on 6,000 rows of 16 dimensions and rank 3, where the
        // hedge alone left 14% of the neighbours out at any number of lists). (With the f16 copy,
        // what its rounding does to the row's <A, y> is a second error of the same kind, independent
        // of the first: its variance adds, at most `basis_var` |y|^2, with |y|^2 = 2 (|b|^2 / 2).)
        let narrowing = Narrow { noise: &noise, hedge, basis_var };
        let spread = |levels: &[Level], r: usize, lower: f64, upper: f64| -> f64 { narrowing.spread(levels, r, lower, upper) };
        let (mut next, mut runs, mut plain) = (0, Vec::<Range<usize>>::new(), Vec::<Range<usize>>::new());
        // A search that guesses reads the first level of about a share of the rows it sweeps at
        // most (`SEED_PAST_SHARE`, `PAST_SHARE`), in two rounds, the nearest lists and the rest.
        // Until a round's sketches have let through more than its share, nothing is kept beside
        // what they let through; from then on, what they allow each row (`seen`), and only the
        // rows above a bar of the round's own on that (`most`) are read. (Per row asked for, at
        // least `PAST_ASKED`; and not once the levels show, on at least the rows a round may let
        // through whatever its share, that the sketch does not rank the rows it lets through:
        // `PAST_FINISHED`.)
        let asked = k.max(PAST_ASKED) as f64;
        let toward_all = |share: f64| if read >= 1.0 { f64::INFINITY } else { share * asked / (1.0 - read.powi(3)) };
        let (seed_share, most_share, least) = (toward_all(SEED_PAST_SHARE), toward_all(PAST_SHARE), PAST_LEAST * asked);
        // (the round being read: 0 the nearest lists, 1 the rest; where in `order` its sketches
        // began to be read and the rows of its lists from there; the rows it let through while
        // it did not keep what they were allowed, and the rows it swept; whether it keeps that
        // now, and from how many rows swept the bar of the rest is set again)
        let (mut round, mut round_from, mut round_rows, mut let_through, mut round_swept, mut keeping, mut check_at) = (usize::MAX, 0, 0usize, 0usize, 0usize, false, 0usize);
        let (mut most, mut guard) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        // (the rows read past their sketches, and how many of them went past every level; whether
        // the share is given up)
        let (mut past_read, mut past_finished, mut unranked) = (0usize, 0usize, false);
        // (the first list's front rows, in row order (`FRONT_PER_K`); whether the batch now read is
        // that list again, for the rest of its rows; where that batch starts, once the front is read)
        let (mut front, mut again, mut back_to) = (Vec::<usize>::new(), false, None::<usize>);
        // (the lists order[..dir_to] have had their offsets checked: all of them where a filter had
        // the offsets checked whole above and no sketch blocks are read, which leaves none of
        // a list's offsets unchecked)
        let mut dir_to = if include.is_some() && sketch.is_none() { order.len() } else { 0 };
        let mut read: Vec<usize> = Vec::new(); // (rows as a kernel read them, for their sums)
        'scan: while next < order.len() {
            // One list at a time until k rows are bounded (the bar comes from the nearest lists);
            // after that, lists by the batch, so that what a sweep costs to set up is paid once for
            // several short lists. Under a sparse filter, in a search of every list, as many lists
            // as hold `SPARSE_AHEAD` of the rows it keeps (or one that holds more): each row is
            // still asked for that many rows ahead, by the batch before its own, and the rows of
            // lists that hold one or two each are read four at a time, not a list (and a call to
            // each kernel) at a time. A batch reads its rows' first two levels against the bar as
            // it was when the batch began, then each row on against the bar as it is: on the
            // tests' segments the rows with bounds came back the same, bit for bit, as one list at
            // a time, and only the closing row was at times another row ruled out. (1M rows of
            // 768 dimensions in 15,714 lists, under a filter that keeps one row in 1,000: 0.53 ms
            // a search one list at a time, 0.42 ms by the batch; one in 10,000, 98 µs and 89 µs.
            // A search of some lists, at a share of 0.5, gained nothing, so it still reads one
            // list at a time and returns what it did, bit for bit; as does a list whose centre
            // leans, read with its own set of the query's levels.)
            let this_again = std::mem::take(&mut again);
            let (start, mut covered) = (next, 0);
            // (a list read again after its front: on its own)
            while next < order.len() && (next == start || (!this_again && set(&heap) && if sparse { every && start >= near && picked[next + 1] - picked[start] <= SPARSE_AHEAD } else { covered < BATCH })) {
                // (each list's offsets checked before they are used: the rows read, the copies, the
                // sketch blocks; once, though a list is read again or asked for ahead)
                if next >= dir_to && !checks.dir(order[next].1) {
                    break 'scan;
                }
                dir_to = dir_to.max(next + 1);
                covered += (self.off[order[next].1 + 1] - self.off[order[next].1]) as usize;
                next += 1;
            }
            let q0 = &ql[0];
            batch_lean.clear();
            for at in start..next.min(near) {
                if lean_of[at] != u32::MAX {
                    let k = batch_lean.len();
                    if lq.len() == k {
                        lq.push(ql.clone());
                    }
                    let own = &lean_rests[lean_of[at] as usize * nl..][..nl];
                    lq[k].iter_mut().zip(own).for_each(|(q, &rest)| q.rest = rest);
                    batch_lean.push((at, k));
                }
            }
            if probes < lists && !sparse && set(&heap) && sketch.as_ref().map_or(self.swept[0].codes.len(), |(s, _)| s.blocks.len()) > READ_AHEAD_FROM {
                // The lists of a partial search lie scattered through a segment too large to sit in
                // cache, and nothing tells the machine where the scan goes next: ask now for the
                // rows of the batch after this one. (1M rows, 512 lists: 0.31 ms without, 0.26 with.
                // Not under a sparse filter, which reads a row or two of a list and asks for those
                // itself, lists ahead: asking for whole lists made 4,096 lists at one row in 100
                // take 6.2 ms.)
                for (i, &(_, list)) in order.iter().enumerate().skip(next).take(next - start) {
                    if i >= dir_to && !checks.dir(list) {
                        break 'scan;
                    }
                    dir_to = dir_to.max(i + 1);
                    for (i, (levels, off, ..)) in stores.iter().enumerate().filter_map(|(i, s)| s.as_ref().map(|s| (i, s))) {
                        match &sketch {
                            Some((s, _)) if i == 0 => prefetch_span(&s.blocks[s.off[list] as usize * s.block_bytes()..s.off[list + 1] as usize * s.block_bytes()]),
                            _ => prefetch_rows(if i == 0 { &self.swept[0] } else { &levels[0] }, off[list] as usize..off[list + 1] as usize),
                        }
                    }
                }
            }
            for (s, &(levels, off, ids, include, via)) in stores.iter().enumerate().filter_map(|(s, store)| store.as_ref().map(|store| (s, store))) {
                if this_again && s != 0 {
                    continue; // (the other stores read this list whole with the front)
                }
                // (the first level where rows are read one by one, and where a sweep reads whole
                // lists: the segment's own sections of it, where it keeps them besides the records)
                let first = &levels[0];
                let by_list = if s == 0 { &self.swept[..] } else { levels };
                let mut fronting = false; // (whether this batch reads the first list's front)
                // (only the segment's rows and their copies lie in its bytes; rows added since are the host's)
                let mapped_advice = (*advise).filter(|_| s < 2);
                let mut sketched = false; // (whether these rows are read past their sketches)
                // The rows of the batch's leaning lists and their sets, as each is read
                // (`leaned!(at, rows)`: the set of the list at that place in `order`, if it leans).
                bent.clear();
                macro_rules! leaned {
                    ($at:expr, $rows:expr) => {{
                        let at = $at;
                        batch_lean.iter().find(|&&(a, _)| a == at).map(|&(_, k)| {
                            bent.push(($rows, k));
                            k
                        })
                    }};
                }
                runs.clear();
                for &(_, list) in &order[start..next] {
                    let rows = off[list] as usize..off[list + 1] as usize;
                    match runs.last_mut() {
                        Some(last) if last.end == rows.start => last.end = rows.end, // stored side by side: one run
                        _ if rows.is_empty() => {}
                        _ => runs.push(rows),
                    }
                }
                alive.clear();
                // (where the batch's rows had their first level read and checked: the records, or the
                // first level's own sections where a sweep read the lists whole; a row that goes on
                // past it is bounded with that copy, which is the one checked)
                let mut read_from = levels;
                if sparse && s == 0 {
                    // (the batch's lists are at start..next in `order`; its rows, these)
                    let (from, to) = (picked[start], picked[next]);
                    included.get(from + SPARSE_AHEAD..(to + SPARSE_AHEAD).min(included.len())).unwrap_or(&[]).iter().for_each(|&r| {
                        prefetch(first, r);
                        checks.prefetch(s, levels.len(), 0, r);
                    });
                    if let Some(advise) = mapped_advice.filter(|_| self.sketch.is_some()) {
                        included[from..to].iter().for_each(|&r| advise_row(first, r, advise));
                    }
                    let deeper = levels.get(1);
                    let list = order[start].1;
                    let leaning = leaned!(start, off[list] as usize..off[list + 1] as usize); // (a batch of lists has none that leans)
                    let q0 = leaning.map_or(q0, |k| &lq[k][0]);
                    // (with sums, as they are read, and checked before what is read is used; the
                    // last level's rows have their ids too)
                    let mut lanes = checks.lanes(s).filter(|_| levels.len() > 1);
                    if lanes.is_none() && !checks.rows(s, levels, ids, 0, included[from..to].iter().copied()) {
                        break 'scan;
                    }
                    first_rows(first, &included[from..to], q0, &mut |r, ub, known| {
                        touch_row(first, r);
                        if ub >= cut {
                            alive.push((ub, r, known));
                            if let Some(l) = deeper {
                                prefetch(l, r);
                            }
                        } else if beyond.is_none() && first_of(first, q0, r, q0.proof).0 < cut {
                            beyond = Some((s, r));
                        }
                    }, lanes.as_mut().map(|l| (l, 0)));
                    if lanes.is_some_and(|l| !checks.read_rows(s, levels, 0, included[from..to].iter().copied(), &l)) {
                        break 'scan;
                    }
                } else {
                    let included = |r: usize| include.is_none_or(|b| {
                        let at = via.map_or(r, |src| src[r] as usize);
                        b[at / 64] >> (at % 64) & 1 == 1
                    });
                    let deeper = levels.get(1);
                    if let Some((sk, qs)) = sketch.as_ref().filter(|_| s == 0 && cut > f32::NEG_INFINITY) {
                        // Once there is a bar, the built rows' sketches first: the first level is
                        // read only for the rows their sketches do not dismiss (asked for as they
                        // are found, read once the batch's sketches are done).
                        past.clear();
                        // (at most about a share of them: see above; not the first list, read again
                        // after its front, which the share did not count before there was a front)
                        if !this_again {
                        let r = (start >= seeds) as usize;
                        let end = if r == 0 { seeds } else { order.len() };
                        if r != round {
                            (round, round_from, let_through, round_swept, keeping, most, guard) = (r, start, 0, 0, false, f32::NEG_INFINITY, f32::NEG_INFINITY);
                            round_rows = order[start..end].iter().map(|&(_, list)| (off[list + 1] - off[list]) as usize).sum::<usize>().max(1);
                            check_at = round_rows / 64;
                            seen.clear();
                        }
                        // The nearest lists may let through `SEED_PAST_SHARE` of their rows, all told;
                        // the rest, read in the order they are stored, `PAST_SHARE` of those swept so
                        // far, looked at each time those double; either at least `PAST_LEAST`.
                        let checked = r == 0 || round_swept >= check_at.max(1);
                        let want = (if r == 0 { seed_share * round_rows as f64 } else { most_share * round_swept as f64 }).max(least);
                        if checked && !keeping && !unranked && let_through as f64 > want {
                            // More than its share passed: from now on what the sketches allow each
                            // row is kept, starting with the rows of the lists already read.
                            keeping = true;
                            for &(x, list) in &order[round_from..start] {
                                sketch_sweep(sk, list, off[list] as usize..off[list + 1] as usize, qs, -x, cut, &mut |r, ub| {
                                    if included(r) && (front.is_empty() || front.binary_search(&r).is_err()) {
                                        seen.push(key(ub - x));
                                    }
                                });
                            }
                            // (checked as soon as swept, before what they allow is used: see below)
                            if !checks.sketches(order[round_from..start].iter().map(|o| o.1)) {
                                break 'scan;
                            }
                        }
                        if checked && keeping {
                            let rank = (want as usize).max(1);
                            if r == 0 {
                                // The nearest lists come nearest first, so what they let through
                                // thins out as they are read: a row is read only if it is among the
                                // `rank` the sketches allow most so far (so about `rank` times the
                                // log of how many more pass are read, not `rank`), or nearly: the
                                // bar is set again once a quarter of `rank` more are seen, so that
                                // setting it costs a few steps a row read.
                                if seen.len() > rank + rank / 4 {
                                    most = nth_largest(seen, rank);
                                    guard = most;
                                    seen.truncate(rank);
                                }
                            } else {
                                // The rest's bar is set at its share of the rows seen. Of the rows not
                                // yet seen, only those above `guard` can matter to the bars to come
                                // (each at most twice as deep as this one): the sweeps hand on no
                                // others, and only those seen are kept.
                                round_check(seen, rank, &mut most, &mut guard);
                                check_at = 2 * round_swept;
                            }
                        } else if checked && r == 1 {
                            check_at = 2 * round_swept;
                        }
                        round_swept += runs.iter().map(|r| r.len()).sum::<usize>();
                        }
                        let floor = cut.max(guard);
                        for &(x, list) in &order[start..next] {
                            #[cfg(feature = "pages")]
                            touch(&sk.blocks[sk.off[list] as usize * sk.block_bytes()..sk.off[list + 1] as usize * sk.block_bytes()]);
                            // (`ub - x` is the most the sketch allows the row: x is minus the list's reach)
                            sketch_sweep(sk, list, off[list] as usize..off[list + 1] as usize, qs, -x, floor, &mut |r, ub| {
                                if !included(r) || (!front.is_empty() && front.binary_search(&r).is_ok()) {
                                    return;
                                }
                                if keeping {
                                    seen.push(key(ub - x));
                                    if ub - x < most {
                                        return;
                                    }
                                }
                                // (nine in ten of these outlast the first level too: ask for both)
                                prefetch(first, r);
                                if let Some(l) = deeper {
                                    prefetch(l, r);
                                }
                                if let Some(advise) = mapped_advice {
                                    // (where rows have sketches, the first level is read row by row too)
                                    advise_row(first, r, advise);
                                    if let Some(l) = deeper {
                                        advise_row(l, r, advise);
                                    }
                                }
                                // (its stored sums, checked before the row is read)
                                checks.prefetch(s, levels.len(), 0, r);
                                past.push(r);
                            });
                        }
                        // The lists' sketch blocks are checked once they are swept, in cache, and
                        // before what the sweeps let through is used: a check ahead of each sweep
                        // waited for memory where the sweep's own work hides it, and the lists as one
                        // stream are multiplied out once a `check::CHUNK` blocks, not once a list. (On
                        // a mismatch the search stops: what the sweeps kept is dropped.)
                        if !checks.sketches(order[start..next].iter().map(|o| o.1)) {
                            break 'scan;
                        }
                        if !keeping && !this_again {
                            let_through += past.len();
                        }
                        (sketched, past_read) = (true, past_read + if this_again { 0 } else { past.len() });
                        *passed += past.len() as u64;
                        // (with sums, as they are read, and checked before what is read is used)
                        let mut lanes = checks.lanes(s).filter(|_| levels.len() > 1);
                        if lanes.is_none() && !checks.rows(s, levels, ids, 0, past.iter().copied()) {
                            break 'scan;
                        }
                        // (four rows at a time where written by hand, each as `first_of` gives it)
                        let mut each = |r: usize, ub: f32, known: f32| {
                            touch_row(first, r);
                            if ub >= cut {
                                alive.push((ub, r, known));
                            } else if beyond.is_none() && first_of(first, q0, r, q0.proof).0 < cut {
                                beyond = Some((s, r)); // ruled out with proof: a row to close the result with
                            }
                        };
                        if batch_lean.is_empty() {
                            first_rows(first, past, q0, &mut each, lanes.as_mut().map(|l| (l, 0)));
                        } else {
                            // (the rows of each list in turn, with the list's levels: they were let
                            // through list by list, in the batch's order)
                            // (past[from..at] wait to be read with the query's own levels)
                            let (mut from, mut at) = (0, 0);
                            for (place, &(_, list)) in order[start..next].iter().enumerate() {
                                let rows = off[list] as usize..off[list + 1] as usize;
                                let n = past[at..].iter().take_while(|r| rows.contains(r)).count();
                                if n > 0 {
                                    if let Some(k) = leaned!(start + place, rows) {
                                        first_rows(first, &past[from..at], q0, &mut each, lanes.as_mut().map(|l| (l, from)));
                                        first_rows(first, &past[at..at + n], &lq[k][0], &mut each, lanes.as_mut().map(|l| (l, at)));
                                        from = at + n;
                                    }
                                    at += n;
                                }
                            }
                            assert!(at == past.len());
                            first_rows(first, &past[from..], q0, &mut each, lanes.as_mut().map(|l| (l, from)));
                        }
                        if lanes.is_some_and(|l| !checks.read_rows(s, levels, 0, past.iter().copied(), &l)) {
                            break 'scan;
                        }
                    } else if let Some(best) = sketch.as_ref().filter(|_| s == 0 && front.is_empty() && !this_again && radius.is_none() && batch_lean.is_empty() && found.is_empty() && next == start + 1).and_then(|(sk, qs)| {
                        // No bar yet: the list's rows its sketch allows most, if it has more
                        let (x, list) = order[start];
                        let mut allowed: Vec<(f32, usize)> = Vec::new();
                        #[cfg(feature = "pages")]
                        touch(&sk.blocks[sk.off[list] as usize * sk.block_bytes()..sk.off[list + 1] as usize * sk.block_bytes()]);
                        sketch_sweep(sk, list, off[list] as usize..off[list + 1] as usize, qs, -x, f32::NEG_INFINITY, &mut |r, ub| {
                            if included(r) {
                                allowed.push((ub, r));
                            }
                        });
                        // (checked as swept, before what it allows is used)
                        if !checks.sketch(list) {
                            return None; // (and the search stops below)
                        }
                        let m = (FRONT_PER_K * k).max(FRONT_LEAST);
                        (allowed.len() > m).then(|| {
                            allowed.select_nth_unstable_by(m - 1, |a, b| b.0.total_cmp(&a.0));
                            let mut rows: Vec<usize> = allowed[..m].iter().map(|a| a.1).collect();
                            rows.sort_unstable();
                            rows
                        })
                    }) {
                        // ... read to every level first (`FRONT_PER_K`); the list is read again after them
                        let mut lanes = checks.lanes(s).filter(|_| levels.len() > 1);
                        if lanes.is_none() && !checks.rows(s, levels, ids, 0, best.iter().copied()) {
                            break 'scan;
                        }
                        if let Some(advise) = mapped_advice {
                            best.iter().for_each(|&r| advise_row(first, r, advise));
                        }
                        best.iter().for_each(|&r| prefetch(first, r));
                        first_rows(first, &best, q0, &mut |r, ub, known| {
                            touch_row(first, r);
                            alive.push((ub, r, known));
                        }, lanes.as_mut().map(|l| (l, 0)));
                        if lanes.is_some_and(|l| !checks.read_rows(s, levels, 0, best.iter().copied(), &l)) {
                            break 'scan;
                        }
                        (front, back_to, fronting) = (best, Some(start), true);
                    } else {
                        // The lists whole: their first level as a sweep reads it (`by_list`).
                        let first = &by_list[0];
                        read_from = by_list;
                        // (with sums, as they are read; the last level's rows have their ids too)
                        let mut lanes = checks.lanes(s).filter(|_| levels.len() > 1);
                        if !checks.ok() || (lanes.is_none() && !checks.rows(s, by_list, ids, 0, runs.iter().flat_map(|rows| rows.clone()))) {
                            break 'scan;
                        }
                        runs.iter().for_each(|rows| rows.clone().for_each(|r| touch_row(first, r)));
                        if let Some(advise) = mapped_advice.filter(|_| s == 0 && self.sketch.is_some() && !self.first_twice()) {
                            // (the first level, read row by row where rows have sketches: these lists
                            // whole; not its own sections of `MAGIC_08`, which only sweeps read)
                            for rows in runs.iter().filter(|rows| !rows.is_empty()) {
                                // (rows in records: the records whole, which hold the first level)
                                let last = rows.end - 1;
                                advise(crate::build::bytes_of(&first.codes[rows.start * first.stride..last * first.stride + first.bytes()]));
                                advise(crate::build::bytes_of(&first.meta[rows.start * first.mstride..=last * first.mstride]));
                            }
                        }
                        let mut keep = |r: usize, ub: f32, known: f32| {
                            if included(r) && (front.is_empty() || front.binary_search(&r).is_err()) {
                                alive.push((ub, r, known));
                                if let Some(l) = deeper {
                                    prefetch(l, r);
                                    checks.prefetch(s, levels.len(), 1, r);
                                }
                            }
                        };
                        if batch_lean.is_empty() {
                            first_level(first, &runs, q0, cut, &mut keep, lanes.as_mut().map(|l| (l, 0)));
                        } else {
                            // (the runs as above, but a list whose centre leans on its own, with its
                            // levels; `plain` the runs waiting to be read with the query's; `at` the
                            // rows read before them, where they stand in the sums' stream)
                            plain.clear();
                            let mut at = 0;
                            for (place, &(_, list)) in order[start..next].iter().enumerate() {
                                let rows = off[list] as usize..off[list + 1] as usize;
                                if rows.is_empty() {
                                    continue;
                                }
                                if let Some(k) = leaned!(start + place, rows.clone()) {
                                    let waiting = plain.iter().map(|r| r.len()).sum::<usize>();
                                    first_level(first, &plain, q0, cut, &mut keep, lanes.as_mut().map(|l| (l, at)));
                                    first_level(first, std::slice::from_ref(&rows), &lq[k][0], cut, &mut keep, lanes.as_mut().map(|l| (l, at + waiting)));
                                    at += waiting + rows.len();
                                    plain.clear();
                                } else {
                                    match plain.last_mut() {
                                        Some(last) if last.end == rows.start => last.end = rows.end,
                                        _ => plain.push(rows),
                                    }
                                }
                            }
                            first_level(first, &plain, q0, cut, &mut keep, lanes.as_mut().map(|l| (l, at)));
                        }
                        if lanes.is_some_and(|l| !checks.summed(s, by_list, off, order[start..next].iter().map(|o| o.1), runs.iter().flat_map(|rows| rows.clone()), &l)) {
                            break 'scan;
                        }
                        if beyond.is_none() && cut > f32::NEG_INFINITY {
                            // a row of these lists that is ruled out with proof, to close the result with
                            beyond = runs.iter().flat_map(|rows| rows.clone()).find(|&r| included(r) && front.binary_search(&r).is_err() && first_of(first, q0, r, q0.proof).0 < cut).map(|r| (s, r));
                        }
                    }
                }
                if sparse && s == 0 {
                    *swept += (picked[next] - picked[start]) as u64; // (the rows the filter keeps: the only ones read)
                } else if !fronting {
                    *swept += runs.iter().map(|r| r.len() as u64).sum::<u64>(); // (a list read for its front is counted when read again)
                }
                // (a row's levels: its list's set if it leans, else the query's; the lists by where
                // their rows start, which do not overlap, so a row's list is found by halving)
                bent.sort_unstable_by_key(|(rows, _)| rows.start);
                let q_of = |r: usize| -> &[QLevel] {
                    let at = bent.partition_point(|(rows, _)| rows.start <= r);
                    match at.checked_sub(1).map(|at| &bent[at]) {
                        Some((rows, k)) if r < rows.end => &lq[*k][..],
                        _ => &ql[..],
                    }
                };
                *outlasted += alive.len() as u64;
                let mut from = 1; // the level each of `alive` goes on from
                if !set(&heap) {
                    alive.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap()); // until k rows are bounded, most promising first
                } else if levels.len() > 1 {
                    // The second level for all of the list's survivors at once; the few rows past it go on one by one.
                    alive.iter().for_each(|a| touch_row(&levels[1], a.1));
                    // (with sums, as they are read, unless the level is the last, whose rows have
                    // their ids too; checked before what is read is used)
                    let mut lanes = checks.lanes(s).filter(|_| levels.len() > 2);
                    if lanes.is_none() && !checks.rows(s, levels, ids, 1, alive.iter().map(|a| a.1)) {
                        break 'scan;
                    }
                    if lanes.is_some() {
                        read.clear();
                        read.extend(alive.iter().map(|a| a.1));
                    }
                    if let Some(advise) = mapped_advice.filter(|_| !sketched) {
                        alive.iter().for_each(|a| advise_row(&levels[1], a.1, advise));
                    }
                    // (while no row closes the result yet: the rows before this level, to find one it rules out with proof)
                    let before: Vec<(usize, f32)> = if beyond.is_none() { alive.iter().map(|a| (a.1, a.2)).collect() } else { Vec::new() };
                    if bent.is_empty() || !deep {
                        next_level(&levels[1], &ql[1], cut, alive, lanes.as_mut().map(|l| (l, 0)));
                    } else {
                        let most = bent.iter().fold(ql[1].rest, |m, &(_, k)| m.max(lq[k][1].rest));
                        next_level_leaning(&levels[1], &ql[1], most, |r| q_of(r)[1].rest, cut, alive, lanes.as_mut().map(|l| (l, 0)));
                    }
                    if lanes.is_some_and(|l| !checks.read_rows(s, levels, 1, read.iter().copied(), &l)) {
                        break 'scan;
                    }
                    if !before.is_empty() && before.len() > alive.len() {
                        let proof = QLevel { rest: ql[1].proof, ..ql[1].clone() };
                        beyond = before.iter().filter(|&&(r, _)| alive.iter().all(|a| a.1 != r)).find(|&&(r, known)| {
                            let (dot, fine) = level_dots(&levels[1], &proof, r);
                            grow(&levels[1], &proof, r, known, dot, fine).0 < cut
                        }).map(|&(r, _)| (s, r));
                    }
                    from = 2;
                }
                // The rows go on a level at a time from here, each to its end: ask for the next level
                // a few rows ahead. (Only that one: most rows stop there, and asking for the deeper
                // levels too spent a fifth of the slowest queries' time in this loop on bytes never
                // read: 7.0 ms against 5.6 at 512 lists on Cohere's 10M rows.)
                let next = &levels[from.min(levels.len())..(from + 1).min(levels.len())];
                if let Some(advise) = mapped_advice {
                    alive.iter().filter(|a| a.0 >= cut).for_each(|&(_, r, _)| next.iter().for_each(|l| advise_row(l, r, advise)));
                }
                alive.iter().take(ROW_AHEAD).for_each(|&(_, r, _)| {
                    next.iter().for_each(|l| prefetch(l, r));
                    checks.prefetch(s, levels.len(), from, r);
                });
                // Asked to (below), that level is checked here for every row that may read it, at
                // the bar as it stands (which only rises), and not again in the loop. (Done so for
                // sums alone, as one group, it cost as much as one row at a time on Cohere 1M.)
                let ahead = from + 1 < levels.len() && mapped_advice.is_some();
                if ahead && !checks.rows(s, levels, ids, from, alive.iter().filter(|a| a.0 >= cut).map(|a| a.1)) {
                    break 'scan;
                }
                // Asked to (a host whose map is short of memory): the rows that pass that level at
                // the bar as it stands are asked for at the level after it, and for their ids, before
                // the loop below reads any. The bar only rises, so these are all the rows the loop
                // can read there; each would otherwise wait for the disk in turn (at 4 GB for Cohere's
                // 10M rows, 40 to 55 such waits a query). The loop is the same, and so is the answer.
                if let Some(advise) = mapped_advice.filter(|_| from + 1 < levels.len()) {
                    // (the level these read is checked above)
                    let (l, deeper) = (&levels[from], &levels[from + 1]);
                    for &(_, r, known) in alive.iter().filter(|a| a.0 >= cut) {
                        let q = &(if deep && !bent.is_empty() { q_of(r) } else { &ql[..] })[from];
                        let [l1, err, rho, half] = *l.num(r);
                        let (dot, fine) = level_dots(l, q, r);
                        let known = known
                            + if q.fine.is_empty() {
                                q.scale * dot as f32 + q.half * l1 + q.norm * err
                            } else {
                                q.scale * dot as f32 + q.fine_scale * fine as f32 + q.half * l1 + q.norm * err
                            };
                        if known + q.rest * rho - half >= cut {
                            advise_row(deeper, r, advise);
                            advise(crate::build::bytes_of(&ids[r..r + 1]));
                        }
                    }
                }
                'row: for (i, &(ub, r, mut known)) in alive.iter().enumerate() {
                    if let Some(&(_, ahead, _)) = alive.get(i + ROW_AHEAD) {
                        next.iter().for_each(|l| prefetch(l, ahead));
                        checks.prefetch(s, levels.len(), from, ahead);
                    }
                    if ub < cut {
                        // (a list read before the bar existed has no other way to offer a closing row)
                        if beyond.is_none() && first_of(&read_from[0], q0, r, q0.proof).0 < cut {
                            beyond = Some((s, r));
                        }
                        continue;
                    }
                    for (li, (l, q)) in levels.iter().zip(if deep && !bent.is_empty() { q_of(r) } else { &ql[..] }).enumerate().skip(from) {
                        if !(ahead && li == from) && !checks.row(s, levels, ids, li, r) {
                            break 'scan;
                        }
                        touch_row(l, r);
                        let [l1, err, rho, half] = *l.num(r);
                        let (dot, fine) = level_dots(l, q, r);
                        known += if q.fine.is_empty() {
                            q.scale * dot as f32 + q.half * l1 + q.norm * err
                        } else {
                            q.scale * dot as f32 + q.fine_scale * fine as f32 + q.half * l1 + q.norm * err
                        };
                        if known + q.rest * rho - half < cut {
                            if beyond.is_none() && known + q.proof * rho - half < cut {
                                beyond = Some((s, r));
                            }
                            continue 'row;
                        }
                    }
                    // Past every level: bound the row from both sides with unrounded weights.
                    *finished += 1;
                    past_finished += (sketched && !this_again) as usize;
                    read_from.iter().for_each(|l| touch_row(l, r));
                    let (lower, upper) = bounds(read_from, r);
                    let limit = radius.unwrap_or(if heap.len() == k { heap.peek().unwrap().0 } else { f64::INFINITY });
                    if lower > limit {
                        beyond.get_or_insert((s, r));
                        continue;
                    }
                    if second.is_some() && found.iter().any(|h| h.id == ids[r]) {
                        continue; // met already, as the row or as its copy
                    }
                    #[cfg(feature = "pages")]
                    touch(&ids[r..r + 1]);
                    found.push(Hit { id: ids[r], lower, upper });
                    if radius.is_some() {
                        continue;
                    }
                    heap.push(Kept(upper, ids[r]));
                    if heap.len() > k {
                        heap.pop();
                    }
                    cut = bar(&heap);
                    if narrow {
                        let share = spread(read_from, r, lower, upper);
                        shares.push(share);
                        let centre = (lower + upper) / 2.0;
                        tops.push(Kept(centre + (1.0 + share) / 2.0 * (upper - centre), ids[r]));
                        if tops.len() > k {
                            tops.pop();
                        }
                        cut = bar(&tops);
                    }
                }
                if sketched && !this_again && past_unranked(past_read, past_finished, least) {
                    // The levels set apart few of the rows the sketches let through: they do not
                    // rank them (see `PAST_FINISHED`). Every row they let through is read.
                    (unranked, keeping, most, guard) = (true, false, f32::NEG_INFINITY, f32::NEG_INFINITY);
                }
            }
            if let Some(at) = back_to.take() {
                (next, again) = (at, true); // the rest of the first list, with the bar its front set
            }
        }
        if !checks.ok() {
            return Vec::new();
        }
        // A search of some lists closes its result with a row it ruled out with proof, met on the
        // way. Near a group of near-copies the sketches dismiss every other row of the lists read,
        // and a row dismissed by its sketch is never one: the host cannot then release the rows it
        // holds, and searches again, wider (138,000 rows of Cohere's 768 dimensions with 2,000
        // groups of 20 near-copies: at calipers.recall 0.95 a query near a group took 6.5 ms, 6.5 at
        // calipers.tail 1, 3.1 with calipers.k 40, and the exact search 2.1). So, of the lists read
        // that do not lean, farthest first, a few rows not found (`CLOSING_TRIES`), checked whole,
        // and the first whose lower bound from every level is past the k-th upper bound closes
        // the result: a row farther than every row the host needs, so that it can release them.
        // (Any row will do, wherever it lies; the first level alone left 6 of 120 searches near a
        // group in the test below without one. Where a list leans, the query's own levels would
        // not bound its rows. A search of every list needs none: the host knows it has every row.)
        if beyond.is_none() && probes < lists && radius.is_none() && set(&heap) {
            if let Some((levels, off, ids, include, None)) = stores[0] {
                let kth = heap.peek().unwrap().0;
                let mut met: Vec<u64> = found.iter().map(|h| h.id).collect();
                met.sort_unstable();
                let usable = |r: usize| include.is_none_or(|b| b[r / 64] >> (r % 64) & 1 == 1) && met.binary_search(&ids[r]).is_err();
                let mut tries = 0;
                'close: for at in (0..next.min(order.len())).rev().filter(|&at| at >= near || lean_of[at] == u32::MAX) {
                    let list = order[at].1;
                    for r in (off[list] as usize..off[list + 1] as usize).filter(|&r| usable(r)) {
                        if tries == CLOSING_TRIES {
                            break 'close;
                        }
                        tries += 1;
                        if !(0..levels.len()).all(|li| checks.row(0, levels, ids, li, r)) {
                            return Vec::new();
                        }
                        if bounds(levels, r).0 > kth {
                            beyond = Some((0, r));
                            break 'close;
                        }
                    }
                }
            }
        }
        // (the row to close with, as its id and its own true lower bound; not one that is also
        // among the rows found, which a row met as its copy can be: checked whole first, as it
        // may have been ruled out before its deeper levels were read)
        if let Some((s, r)) = beyond {
            let (levels, _, ids, _, _) = stores[s].unwrap();
            if !(0..levels.len()).all(|li| checks.row(s, levels, ids, li, r)) {
                return Vec::new();
            }
        }
        let beyond = beyond
            .map(|(s, r)| {
                let (levels, _, ids, _, _) = stores[s].unwrap();
                (ids[r], bounds(levels, r).0)
            })
            .filter(|&(id, _)| second.is_none() || found.iter().all(|h| h.id != id));
        let kth = if heap.len() == k { heap.peek().unwrap().0 } else { f64::INFINITY };
        // One row past the k-th bound closes the list: a row that was ruled out along the way, or
        // the first one being cut here. Every row left out is farther than `kth`, so that is the
        // bound it is given, whatever tighter bound of its own it may have.
        if narrow && found.iter().filter(|h| h.lower <= kth).count() > k {
            // Rows were already being dropped without proof, so a row whose bounds merely overlap
            // the k-th row's is not worth a visit by the host: the bounds' width is the worst case
            // of what the codes got wrong, and the truth sits near their centre. Keep the rows that
            // still overlap the k-th with the bounds narrowed to each row's share of their width
            // (`spread`: the hedge, or more). To close, a row that was dropped with proof, under
            // its own true bound: far enough, as a rule, for a host reading in order to stop at it.
            let edge = |h: &Hit, share: f64, side: f64| (h.lower + h.upper) / 2.0 + side * share * (h.upper - h.lower) / 2.0;
            let mut tops: Vec<f64> = found.iter().zip(&shares).filter(|(h, _)| h.lower <= kth).map(|(h, &share)| edge(h, share, 1.0)).collect();
            let kth_top = *tops.select_nth_unstable_by(k - 1, |a, b| a.partial_cmp(b).unwrap()).1;
            let mut shares = shares.iter();
            found.retain(|h| {
                let share = *shares.next().unwrap();
                h.lower <= kth && edge(h, share, -1.0) <= kth_top
            });
            if let Some((id, lower)) = beyond {
                found.push(Hit { id, lower, upper: f64::INFINITY });
            }
            found.sort_unstable_by(|a, b| (a.lower, a.id).partial_cmp(&(b.lower, b.id)).unwrap());
            return found;
        }
        found.sort_unstable_by(|a, b| (a.lower, a.id).partial_cmp(&(b.lower, b.id)).unwrap());
        if radius.is_some() {
            return found;
        }
        let within = found.partition_point(|h| h.lower <= kth);
        // (A row dropped against the narrowed bar is only known to be past that bar, which can be
        // nearer than `kth`: it keeps its own true bound when that is less.)
        let closing = found.get(within).map(|h| (h.id, kth)).or(beyond.map(|(id, lower)| (id, if narrow { lower.min(kth) } else { kth })));
        found.truncate(within);
        if let Some((id, lower)) = closing {
            found.push(Hit { id, lower, upper: f64::INFINITY });
        }
        found
    }

    /// A search under a sparse filter (fewer than one row in eight kept), for the k nearest, of
    /// every list (`lists` none) or of some (`lists`, in the order they are stored): it reads the
    /// rows the filter keeps, not the lists. Such a search reads every kept row's first level
    /// whatever order it goes in, so the order of the lists only decides how soon the bar is set;
    /// and ranking the centres (for every list: half of Cohere 1M's 15,627 lists hold a row where
    /// a filter keeps one row in 100), finding each kept row's list, and going through the lists
    /// a few rows (or one list) at a time cost about as much as reading the rows. So the first
    /// level of every kept row is read first, in the order the rows are stored (each asked for
    /// `SPARSE_AHEAD` rows ahead, their sums checked a stream of `KEPT_CHUNK` rows at a time);
    /// then the rows go on to their later levels most promising first (highest upper bound after
    /// the first level), in blocks that double from `KEPT_FIRST`, each selected from the rows
    /// still in doubt and sorted; until a row's upper bound is below the bar, which rules out
    /// every row after it.
    ///
    /// A search of every list has a tail of 1 (`Tail`: it proves): every dismissal is a proof, so
    /// the rows returned with bounds are those whose lower bound is within the k-th upper bound,
    /// with the same bounds, whatever the order; only the closing row (a row ruled out, under the
    /// k-th upper bound, with no upper bound) can be another of the rows ruled out. A search of
    /// some lists that need not prove (`narrow`) drops rows as `scan_checked` does, against the
    /// bar of the narrowed bounds, and returns what it does.
    #[allow(clippy::too_many_arguments)]
    fn scan_kept(&self, k: usize, lists: Option<&[(f32, usize)]>, also: &[(&Extra, Option<&[u64]>)], bounder: &Bounder, narrow: Option<&Narrow>, scratch: &mut Scratch, checks: &Guard) -> Vec<Hit> {
        let Scratch { alive, held, kept, seq, swept, outlasted, finished, advise, .. } = scratch;
        let ql = bounder.ql;
        let (nl, q0) = (self.levels.len(), &ql[0]);
        // Where rows are read from: store 0 the segment's rows (in records where it keeps them so),
        // 2 on the rows added since (1, the copies, is never read here).
        let extra_levels: Vec<Vec<Level>> = also.iter().map(|(extra, _)| extra.levels(self)).collect();
        let stores: Vec<(&[Level], &[u64])> = [(&self.levels[..], self.ids), (&[][..], &[][..])].into_iter().chain(also.iter().zip(&extra_levels).map(|(&(extra, _), levels)| (&levels[..], &extra.ids[..]))).collect();
        let store = |s: usize| stores[s];
        debug_assert!(narrow.is_some() || q0.rest == q0.proof, "a search that proves");
        kept.clear();
        // The segment's rows the filter keeps are in `held`, those of a list in the order they are
        // stored (of every list: `Only::places`); first, their first level.
        {
            let (levels, ids) = store(0);
            let first = &levels[0];
            // (where rows have sketches the first level is read row by row: a host short of memory
            // is told of them, a chunk at a time)
            let advice = (*advise).filter(|_| self.sketch.is_some());
            held.iter().take(SPARSE_AHEAD).for_each(|&r| {
                prefetch(first, r);
                checks.prefetch(0, nl, 0, r); // (and its stored sums)
            });
            for (c, chunk) in held.chunks(KEPT_CHUNK).enumerate() {
                // (with sums, as they are read, and checked before what is read is used; the last
                // level's rows have their ids too)
                let mut lanes = checks.lanes(0).filter(|_| nl > 1);
                if lanes.is_none() && !checks.rows(0, levels, ids, 0, chunk.iter().copied()) {
                    return Vec::new();
                }
                if let Some(advise) = advice {
                    chunk.iter().for_each(|&r| advise_row(first, r, advise));
                }
                for (g, piece) in chunk.chunks(SPARSE_AHEAD).enumerate() {
                    let ahead = c * KEPT_CHUNK + (g + 1) * SPARSE_AHEAD;
                    held.get(ahead..(ahead + SPARSE_AHEAD).min(held.len())).unwrap_or(&[]).iter().for_each(|&r| {
                        prefetch(first, r);
                        checks.prefetch(0, nl, 0, r);
                    });
                    first_rows(first, piece, q0, &mut |r, ub, known| {
                        touch_row(first, r);
                        // (a bound that is not a number passes no bar, as a row with none set yet)
                        if ub >= f32::NEG_INFINITY {
                            kept.push((ub, known, r as u32, 0));
                        }
                    }, lanes.as_mut().map(|l| (l, g * SPARSE_AHEAD)));
                }
                if lanes.is_some_and(|l| !checks.read_rows(0, levels, 0, chunk.iter().copied(), &l)) {
                    return Vec::new();
                }
            }
            *swept += held.len() as u64;
        }
        // The rows added since that are kept (all of them, for rows given without bits), of the
        // lists read.
        let mut added: Vec<usize> = Vec::new();
        for (i, &(extra, bits)) in also.iter().enumerate() {
            let (levels, _) = store(i + 2);
            let rows = extra.ids.len();
            added.clear();
            let mut add = |from: usize, end: usize| match bits {
                None => added.extend(from..end),
                Some(bits) => {
                    let mut r = from;
                    while let Some(at) = next_set(bits, r, end) {
                        added.push(at);
                        r = at + 1;
                    }
                }
            };
            match lists {
                None => add(0, rows),
                Some(order) => order.iter().for_each(|&(_, list)| add(extra.off[list] as usize, extra.off[list + 1] as usize)),
            }
            // (checked before they are read, where they have read checks)
            if !checks.rows(i + 2, levels, &extra.ids, 0, added.iter().copied()) {
                return Vec::new();
            }
            first_rows(&levels[0], &added, q0, &mut |r, ub, known| {
                if ub >= f32::NEG_INFINITY {
                    kept.push((ub, known, r as u32, (i + 2) as u32));
                }
            }, None);
            *swept += added.len() as u64;
        }

        // On, most promising first: first the `first` most promising, chosen by selection, which set
        // the bar; then the rest the bar leaves, in buckets of their upper bound (`KEPT_BUCKETS`),
        // highest first, a block of whole buckets at a time (blocks that double), until the bar
        // rules out every bucket left. (`seq` holds the rows in the order they go on; kept[mid..]
        // the rows the first block's bar ruled out.)
        let mut heap: BinaryHeap<Kept> = BinaryHeap::with_capacity(k + 1);
        let mut found: Vec<Hit> = Vec::new();
        let mut found_at: Vec<(u32, u32)> = Vec::new(); // (each found row's store and row)
        // (a search that need not prove: the narrowed bounds' k-th top, which sets the bar, and
        // each found row's share, in `found`'s order)
        let (mut tops, mut shares) = (BinaryHeap::<Kept>::new(), Vec::<f64>::new());
        let mut beyond: Option<(usize, usize)> = None; // a (store, row) ruled out with proof
        let bar = |heap: &BinaryHeap<Kept>| if heap.len() == k { bounder.bar_at(heap.peek().unwrap().0) } else { f32::NEG_INFINITY };
        let mut cut = f32::NEG_INFINITY;
        let most_first = |a: &(f32, f32, u32, u32), b: &(f32, f32, u32, u32)| b.0.total_cmp(&a.0);
        let first = (2 * k).max(KEPT_FIRST).min(kept.len());
        if first < kept.len() {
            kept.select_nth_unstable_by(first - 1, most_first);
        }
        kept[..first].sort_unstable_by(most_first);
        seq.clear();
        seq.extend_from_slice(&kept[..first]);
        let mut mid = kept.len();
        let (mut at, mut upto) = (0, first); // (the block: seq[at..upto])
        let mut starts = [0usize; KEPT_BUCKETS + 1];
        let mut above = [f32::NEG_INFINITY; KEPT_BUCKETS + 1]; // (the highest upper bound from each bucket on)
        let (mut bucket, mut target, mut bucketed) = (KEPT_BUCKETS, 2 * first, false);
        let mut read: Vec<usize> = Vec::new(); // (rows as a kernel read them, for their sums)
        let mut in_block: Vec<u32> = Vec::new();
        let mut before: Vec<(usize, f32)> = Vec::new();
        loop {
            // (the stores of the rows the bar does not rule out)
            in_block.clear();
            in_block.extend(seq[at..upto].iter().filter(|c| c.0 >= cut).map(|c| c.3));
            in_block.sort_unstable();
            in_block.dedup();
            for &s in in_block.iter() {
                let s = s as usize;
                let (levels, ids) = store(s);
                alive.clear();
                alive.extend(seq[at..upto].iter().filter(|c| c.3 as usize == s && c.0 >= cut).map(|c| (c.0, c.2 as usize, c.1)));
                // (only the segment's rows lie in its bytes; rows added since are the host's)
                let mapped_advice = (*advise).filter(|_| s < 2);
                *outlasted += alive.len() as u64;
                let mut from = 1; // the level each of `alive` goes on from
                if set_of(&heap, k) && nl > 1 {
                    // The second level for all of them at once (asked for together: they lie
                    // scattered); the few rows past it go on one by one.
                    alive.iter().for_each(|a| {
                        touch_row(&levels[1], a.1);
                        prefetch(&levels[1], a.1);
                        checks.prefetch(s, nl, 1, a.1);
                    });
                    // (with sums, as they are read, unless the level is the last, whose rows have
                    // their ids too; checked before what is read is used)
                    let mut lanes = checks.lanes(s).filter(|_| nl > 2);
                    if lanes.is_none() && !checks.rows(s, levels, ids, 1, alive.iter().map(|a| a.1)) {
                        return Vec::new();
                    }
                    if lanes.is_some() {
                        read.clear();
                        read.extend(alive.iter().map(|a| a.1));
                    }
                    if let Some(advise) = mapped_advice {
                        alive.iter().for_each(|a| advise_row(&levels[1], a.1, advise));
                    }
                    // (while no row closes the result yet: the rows before this level, to find one
                    // it rules out with proof)
                    before.clear();
                    if beyond.is_none() {
                        before.extend(alive.iter().map(|a| (a.1, a.2)));
                    }
                    next_level(&levels[1], &ql[1], cut, alive, lanes.as_mut().map(|l| (l, 0)));
                    if lanes.is_some_and(|l| !checks.read_rows(s, levels, 1, read.iter().copied(), &l)) {
                        return Vec::new();
                    }
                    if before.len() > alive.len() {
                        // (`next_level` keeps the rows it keeps in order: those missing were dropped)
                        let proof = QLevel { rest: ql[1].proof, ..ql[1].clone() };
                        let mut at = 0;
                        for &(r, known) in &before {
                            if alive.get(at).is_some_and(|a| a.1 == r) {
                                at += 1;
                                continue;
                            }
                            let (dot, fine) = level_dots(&levels[1], &proof, r);
                            if grow(&levels[1], &proof, r, known, dot, fine).0 < cut {
                                beyond = Some((s, r));
                                break;
                            }
                        }
                    }
                    from = 2;
                }
                // The rows go on a level at a time from here, each to its end: ask for the next
                // level a few rows ahead (as `scan_checked` does).
                let next = &levels[from.min(nl)..(from + 1).min(nl)];
                if let Some(advise) = mapped_advice {
                    alive.iter().filter(|a| a.0 >= cut).for_each(|&(_, r, _)| next.iter().for_each(|l| advise_row(l, r, advise)));
                }
                alive.iter().take(ROW_AHEAD).for_each(|&(_, r, _)| {
                    next.iter().for_each(|l| prefetch(l, r));
                    checks.prefetch(s, nl, from, r);
                });
                // Asked to (a host whose map is short of memory), as `scan_checked` does: that level
                // checked here for every row that may read it, and the rows that pass it at the bar
                // as it stands asked for at the level after it, and for their ids.
                let ahead = from + 1 < nl && mapped_advice.is_some();
                if ahead && !checks.rows(s, levels, ids, from, alive.iter().filter(|a| a.0 >= cut).map(|a| a.1)) {
                    return Vec::new();
                }
                if let Some(advise) = mapped_advice.filter(|_| from + 1 < nl) {
                    let (l, deeper, q) = (&levels[from], &levels[from + 1], &ql[from]);
                    for &(_, r, known) in alive.iter().filter(|a| a.0 >= cut) {
                        let [l1, err, rho, half] = *l.num(r);
                        let (dot, fine) = level_dots(l, q, r);
                        let known = known
                            + if q.fine.is_empty() {
                                q.scale * dot as f32 + q.half * l1 + q.norm * err
                            } else {
                                q.scale * dot as f32 + q.fine_scale * fine as f32 + q.half * l1 + q.norm * err
                            };
                        if known + q.rest * rho - half >= cut {
                            advise_row(deeper, r, advise);
                            advise(crate::build::bytes_of(&ids[r..r + 1]));
                        }
                    }
                }
                'row: for (i, &(ub, r, mut known)) in alive.iter().enumerate() {
                    if let Some(&(_, ahead_row, _)) = alive.get(i + ROW_AHEAD) {
                        next.iter().for_each(|l| prefetch(l, ahead_row));
                        checks.prefetch(s, nl, from, ahead_row);
                    }
                    if ub < cut {
                        if beyond.is_none() && first_of(&levels[0], q0, r, q0.proof).0 < cut {
                            beyond = Some((s, r));
                        }
                        continue;
                    }
                    for (li, (l, q)) in levels.iter().zip(ql).enumerate().skip(from) {
                        if !(ahead && li == from) && !checks.row(s, levels, ids, li, r) {
                            return Vec::new();
                        }
                        touch_row(l, r);
                        let [l1, err, rho, half] = *l.num(r);
                        let (dot, fine) = level_dots(l, q, r);
                        known += if q.fine.is_empty() {
                            q.scale * dot as f32 + q.half * l1 + q.norm * err
                        } else {
                            q.scale * dot as f32 + q.fine_scale * fine as f32 + q.half * l1 + q.norm * err
                        };
                        if known + q.rest * rho - half < cut {
                            if beyond.is_none() && known + q.proof * rho - half < cut {
                                beyond = Some((s, r));
                            }
                            continue 'row;
                        }
                    }
                    // Past every level: bound the row from both sides with unrounded weights.
                    *finished += 1;
                    levels.iter().for_each(|l| touch_row(l, r));
                    let (lower, upper) = bounder.of(levels, r);
                    if heap.len() == k && lower > heap.peek().unwrap().0 {
                        beyond.get_or_insert((s, r));
                        continue;
                    }
                    #[cfg(feature = "pages")]
                    touch(&ids[r..r + 1]);
                    found.push(Hit { id: ids[r], lower, upper });
                    found_at.push((s as u32, r as u32));
                    heap.push(Kept(upper, ids[r]));
                    if heap.len() > k {
                        heap.pop();
                    }
                    cut = bar(&heap);
                    if let Some(narrow) = narrow {
                        let share = narrow.spread(levels, r, lower, upper);
                        shares.push(share);
                        let centre = (lower + upper) / 2.0;
                        tops.push(Kept(centre + (1.0 + share) / 2.0 * (upper - centre), ids[r]));
                        if tops.len() > k {
                            tops.pop();
                        }
                        cut = bar(&tops);
                    }
                }
            }
            if !bucketed {
                bucketed = true;
                // The rest that the bar leaves, at kept[first..mid], in buckets.
                let mut keep = first;
                for i in first..kept.len() {
                    if kept[i].0 >= cut {
                        kept.swap(keep, i);
                        keep += 1;
                    }
                }
                mid = keep;
                let rest = &kept[first..mid];
                let (lo, hi) = rest.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), c| (lo.min(c.0), hi.max(c.0)));
                // (one bucket if the bounds do not spread, or not by a finite amount)
                let scale = if hi > lo && (hi - lo).is_finite() { KEPT_BUCKETS as f32 / (hi - lo) } else { 0.0 };
                let of = |ub: f32| (((hi - ub) * scale) as usize).min(KEPT_BUCKETS - 1);
                let (mut counts, mut most) = ([0usize; KEPT_BUCKETS], [f32::NEG_INFINITY; KEPT_BUCKETS]);
                for c in rest {
                    let b = of(c.0);
                    counts[b] += 1;
                    most[b] = most[b].max(c.0);
                }
                starts[0] = seq.len();
                for b in 0..KEPT_BUCKETS {
                    starts[b + 1] = starts[b] + counts[b];
                }
                for b in (0..KEPT_BUCKETS).rev() {
                    above[b] = most[b].max(above[b + 1]);
                }
                seq.resize(starts[KEPT_BUCKETS], (0.0, 0.0, 0, 0));
                let mut next = starts;
                for c in rest {
                    let b = of(c.0);
                    seq[next[b]] = *c;
                    next[b] += 1;
                }
                bucket = 0;
            }
            // The next block: whole buckets, `target` rows or more; none if the bar rules out every
            // row from here on.
            if bucket >= KEPT_BUCKETS || above[bucket] < cut {
                break;
            }
            at = starts[bucket];
            let mut e = bucket + 1;
            while e < KEPT_BUCKETS && starts[e] - at < target {
                e += 1;
            }
            (upto, bucket, target) = (starts[e], e, target.saturating_mul(2));
        }
        if !checks.ok() {
            return Vec::new();
        }
        if beyond.is_none() && !kept.is_empty() {
            // A row to close the result with: of those ruled out at the first level (with proof, at
            // the bar as it ends, where the search need not prove), the least promising few: of
            // those the first block's bar ruled out, or if none, of those the bar rules out now.
            if mid == kept.len() {
                let mut keep = 0;
                for i in 0..kept.len() {
                    if kept[i].0 >= cut {
                        kept.swap(keep, i);
                        keep += 1;
                    }
                }
                mid = keep;
            }
            // (not a row found on the way: read on while the bar was lower, it can be one the
            // first level rules out at the bar as it ends, and it comes back with its bounds, or
            // as the first row past the k-th)
            found_at.sort_unstable();
            let out = &mut kept[mid..];
            let mut fresh = 0;
            for i in 0..out.len() {
                if found_at.binary_search(&(out[i].3, out[i].2)).is_err() {
                    out.swap(fresh, i);
                    fresh += 1;
                }
            }
            let out = &mut out[..fresh];
            let few = out.len().min(CLOSING_TRIES);
            if few < out.len() {
                out.select_nth_unstable_by(few - 1, |a, b| a.0.total_cmp(&b.0));
            }
            out[..few].sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            beyond = out[..few].iter().map(|c| (c.3 as usize, c.2 as usize)).find(|&(s, r)| narrow.is_none() || first_of(&store(s).0[0], q0, r, q0.proof).0 < cut);
        }
        // (the row to close with: checked whole first, as it may have been ruled out before its
        // deeper levels were read)
        if let Some((s, r)) = beyond {
            let (levels, ids) = store(s);
            if !(0..nl).all(|li| checks.row(s, levels, ids, li, r)) {
                return Vec::new();
            }
        }
        let kth = if heap.len() == k { heap.peek().unwrap().0 } else { f64::INFINITY };
        if narrow.is_some() && found.iter().filter(|h| h.lower <= kth).count() > k {
            // As `scan_checked` closes a search that need not prove: the rows that still overlap
            // the k-th with their bounds narrowed to their share, and a row dropped with proof
            // under its own true bound.
            let edge = |h: &Hit, share: f64, side: f64| (h.lower + h.upper) / 2.0 + side * share * (h.upper - h.lower) / 2.0;
            let mut tops: Vec<f64> = found.iter().zip(&shares).filter(|(h, _)| h.lower <= kth).map(|(h, &share)| edge(h, share, 1.0)).collect();
            let kth_top = *tops.select_nth_unstable_by(k - 1, |a, b| a.partial_cmp(b).unwrap()).1;
            let mut shares = shares.iter();
            found.retain(|h| {
                let share = *shares.next().unwrap();
                h.lower <= kth && edge(h, share, -1.0) <= kth_top
            });
            if let Some((s, r)) = beyond {
                let (levels, ids) = store(s);
                found.push(Hit { id: ids[r], lower: bounder.of(levels, r).0, upper: f64::INFINITY });
            }
            found.sort_unstable_by(|a, b| (a.lower, a.id).partial_cmp(&(b.lower, b.id)).unwrap());
            return found;
        }
        // One row past the k-th bound closes the list: one found past it, or one ruled out. Every
        // row left out is farther than `kth`, so that is the bound it is given (or, where the
        // search need not prove, its own true bound if that is less).
        found.sort_unstable_by(|a, b| (a.lower, a.id).partial_cmp(&(b.lower, b.id)).unwrap());
        let within = found.partition_point(|h| h.lower <= kth);
        let closing = found.get(within).map(|h| (h.id, kth)).or(beyond.map(|(s, r)| {
            let (levels, ids) = store(s);
            (ids[r], if narrow.is_some() { bounder.of(levels, r).0.min(kth) } else { kth })
        }));
        found.truncate(within);
        if let Some((id, lower)) = closing {
            found.push(Hit { id, lower, upper: f64::INFINITY });
        }
        found
    }
}

/// Whether a search under a sparse filter may read the kept rows (`scan_kept`); tests turn it off
/// on their thread (`NO_KEPT`) to compare with the search through the lists.
#[inline(always)]
fn kept_path() -> bool {
    #[cfg(test)]
    if NO_KEPT.with(|c| c.get()) {
        return false;
    }
    true
}

#[cfg(test)]
thread_local! {
    pub(crate) static NO_KEPT: Cell<bool> = const { Cell::new(false) };
}

/// Whether a search of `probes` lists (`read`: their share of the lists with rows) under a sparse
/// filter that keeps `kept` rows (of a segment's `rows` in `lists` lists, and of rows added since)
/// reads every kept row instead (see `scan_checked`): where that is less work, counted in centres
/// ranked (`KEPT_ROW` and the rest). Through the lists it ranks every centre and reads the kept
/// rows of the lists it chooses, about `read` of them, finding them list by list; reading every
/// kept row reads the rest of them too, finding them all in one pass over the filter's bits.
fn reads_every_kept(kept: usize, read: f64, probes: usize, rows: usize, lists: usize) -> bool {
    let every = kept as f64 * (1.0 - read).max(0.0) * KEPT_ROW + rows.div_ceil(64) as f64 * KEPT_WORD;
    let ranked = lists as f64 + probes as f64 * KEPT_LIST;
    every < ranked
}

/// Whether k rows are bounded (there is a bar).
#[inline(always)]
fn set_of(heap: &BinaryHeap<Kept>, k: usize) -> bool {
    heap.len() == k
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `push_set` finds the rows a bit at a time does: bits from none set to all set, sparse runs
    /// either side of 8 words, and every kind of range (within a word, across two, starting and
    /// ending inside or on a word's edge, past runs of empty words).
    #[test]
    fn push_set_finds_every_set_row_in_range() {
        let mut next = rng(0x2545_f491_4f6c_dd1d);
        for &density in if cfg!(miri) { &[0u64, 20_000, u64::MAX][..] } else { &[0, 1, 3, 64, 1000, 1 << 20, u64::MAX] } {
            let words = 64;
            let bits: Vec<u64> = (0..words).map(|_| (0..64).fold(0u64, |w, i| w | ((next() % 1_000_000 < density.min(1_000_000)) as u64) << i)).collect();
            let mut bits = bits;
            if density == u64::MAX {
                bits.iter_mut().for_each(|w| *w = !0);
            }
            // (a run of 20 empty words, and one word set alone after it)
            bits[30..50].iter_mut().for_each(|w| *w = 0);
            bits[51] = 1 << 17;
            let n = words * 64;
            let mut ranges = vec![(0, n), (0, 0), (5, 5), (3, 60), (60, 70), (64, 128), (63, 129), (100, 3000), (1, n - 1)];
            if cfg!(miri) {
                ranges = vec![(0, 0), (3, 60), (60, 70), (64, 128), (100, 800)];
            }
            ranges.extend((0..if cfg!(miri) { 0 } else { 200 }).map(|_| {
                let (a, b) = ((next() % (n as u64 + 1)) as usize, (next() % (n as u64 + 1)) as usize);
                (a.min(b), a.max(b))
            }));
            for (lo, hi) in ranges {
                let mut got = vec![usize::MAX];
                push_set(&bits, lo, hi, &mut got);
                let want: Vec<usize> = std::iter::once(usize::MAX).chain((lo..hi).filter(|&r| bits[r / 64] >> (r % 64) & 1 == 1)).collect();
                assert_eq!(got, want, "density {density}, rows {lo}..{hi}");
            }
        }
    }

    /// The hand-written sweep keeps exactly the rows the plain one keeps: sketches of every width
    /// its loops take apart differently (a multiple of four eight-coordinate pieces or not, either
    /// side of the 256 the 512-bit kernel takes), up to the widest whose sums `sketch_kernel` lets
    /// it carry in 16 bits, tables at random and all at their largest, and lists of every length
    /// to 64 rows, on each kernel the machine has.
    #[test]
    fn the_sketch_kernel_matches_the_plain_one() {
        let mut next = rng(0x9e37_79b9_7f4a_7c15);
        // (under Miri, which runs this some 10,000 times slower, the lengths and widths at each
        // edge of the loops only: the whole set took more than 30 minutes)
        let lens: Vec<usize> = if cfg!(miri) { vec![0, 1, 16, 17, 31] } else { (0..=64).chain([100]).collect() };
        const WIDEST: usize = 258 * 8; // 258 pieces of at most 254: 65,532
        assert!(!sketch_kernel(WIDEST + 8), "sums past 16 bits");
        #[cfg(target_arch = "aarch64")]
        assert!(sketch_kernel(WIDEST));
        let widths: &[usize] = if cfg!(miri) { &[8, 40, 248, 264] } else { &[8, 16, 24, 32, 40, 48, 56, 64, 72, 128, 192, 248, 256, 264, 384, WIDEST] };
        for &dims in widths {
            let mut off = vec![0u64];
            lens.iter().for_each(|&l| off.push(off[off.len() - 1] + l.div_ceil(16) as u64));
            let blocks: Vec<u8> = (0..off[lens.len()] as usize * (2 * dims + 128)).map(|_| next() as u8).collect();
            let s = Sketch { dims, off: &off, blocks: &blocks, units: [1.0; 4] };
            for largest in [false, true] {
                // (the sums grow with the width: `lift` keeps their part of the estimate the same,
                // and `drop` keeps it as small when every sum is the largest)
                let tables = (0..dims / 4).map(|_| std::array::from_fn(|_| if largest { 127 } else { (next() % 128) as u8 })).collect();
                let q = QSketch { tables, lift: 1.8e-3 / (dims / 8) as f32, drop: if largest { 0.43 } else { 0.2 }, base: 1e-3, eps: 2e-4, mid: 1e-4, wide: 3e-3, head2: 9.0 };
                let (mut kept, mut seen) = (0, 0);
                for (list, &len) in lens.iter().enumerate() {
                    let (mut plain, mut fast) = (Vec::new(), Vec::new());
                    sketch_sweep_plain(&s, list, 1000..1000 + len, &q, 0.5, 1000.0, &mut |r, ub| plain.push((r, ub)));
                    sketch_sweep(&s, list, 1000..1000 + len, &q, 0.5, 1000.0, &mut |r, ub| fast.push((r, ub)));
                    assert_eq!(plain, fast, "{dims} coordinates, list of {len} rows, largest tables: {largest}");
                    #[cfg(target_arch = "x86_64")]
                    for isa in [x86::Isa::Ssse3, x86::Isa::Avx2, x86::Isa::Vnni].into_iter().filter(|&i| i <= x86::isa()) {
                        let mut each = Vec::new();
                        assert!(x86::sketch_sweep(isa, &s, list, 1000..1000 + len, &q, 0.5, 1000.0, &mut |r, ub| each.push((r, ub))));
                        assert_eq!(plain, each, "{dims} coordinates, list of {len} rows, largest tables: {largest}, {isa:?}");
                    }
                    (kept, seen) = (kept + plain.len(), seen + len);
                }
                assert!(kept > seen / 10 && kept < seen * 9 / 10, "the bar should split the rows: {kept} of {seen} ({dims} coordinates, largest tables: {largest})");
            }
        }
    }

    /// The share is given up only where the levels set apart too few of at least the rows a round
    /// may let through whatever its share (`past_unranked`): not on the first rows, read while the
    /// bar is loose, where Cohere's 10M rows at k = 100 had up to 65% of the first few hundred go
    /// past every level and no more than 29% of the first 5,000; and from there on, as soon as
    /// more than half have, as on rows with heavy tails, where nearly all do.
    #[test]
    fn the_share_is_given_up_on_no_fewer_rows_than_it_lets_through() {
        for k in [1, 10, 40, 100] {
            let least = PAST_LEAST * k.max(PAST_ASKED) as f64;
            let floor = least as usize;
            // a loose bar's first rows: most of them went past every level, but too few were read
            assert!(!past_unranked(50, 45, least) && !past_unranked(floor - 1, floor - 1, least), "k = {k}");
            assert!(!past_unranked(400, 260, least), "k = {k}: Cohere 10M's first rows at k = 100");
            // from the floor on: more than half, and only that
            assert!(past_unranked(floor, floor / 2 + 1, least) && !past_unranked(floor, floor / 2, least), "k = {k}");
            assert!(!past_unranked(4 * floor, (0.29 * (4 * floor) as f64) as usize, least), "k = {k}: Cohere 10M past the floor");
            assert!(past_unranked(4 * floor, 4 * floor - 3, least), "k = {k}: heavy tails");
        }
    }

    /// The bars of the rounds past the nearest lists (`round_check`) are those of every row seen:
    /// what it drops (below the 4 `rank`-th, or level with it past 4 `rank`) never changes a bar
    /// to come. Checked against keeping everything, with many ties and with none, and a bar that
    /// rises and falls.
    #[test]
    #[cfg_attr(miri, ignore = "safe code, and long: nothing for Miri to check")]
    fn the_bars_past_the_nearest_lists_are_those_of_every_row_seen() {
        let mut next = rng(0x2545_f491_4f6c_dd1d);
        for (spread, rank) in [(1 << 30, 1), (1 << 30, 7), (16, 3), (4, 5), (1 << 20, 40)] {
            let (mut seen, mut all) = (Vec::new(), Vec::<f32>::new());
            let (mut most, mut guard) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for round in 0..60 {
                for _ in 0..(next() % (12 * rank as u64)) {
                    let x = (next() % spread) as f32 * if round % 3 == 0 { -0.5 } else { 0.25 } - 7.0;
                    all.push(x);
                    if x >= guard {
                        seen.push(key(x));
                    }
                }
                let before = seen.len();
                round_check(&mut seen, rank, &mut most, &mut guard);
                let mut sorted = all.clone();
                sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
                if before > 4 * rank {
                    assert_eq!(guard.to_bits(), sorted[4 * rank - 1].to_bits(), "spread {spread}, rank {rank}, round {round}");
                }
                let want = if all.len() > rank && seen.len() > rank { sorted[rank - 1] } else { guard };
                assert_eq!(most.to_bits(), want.to_bits(), "spread {spread}, rank {rank}, round {round}");
                assert!(seen.len() <= 4 * rank, "only the 4 rank largest are kept");
            }
        }
    }

    /// A new row is filed under the list `rank` puts first with every centre ranked whole (the last
    /// of equals) when `Lead` chooses it from fewer bytes: for rows near the data and between its
    /// clusters, routes at random (far from any centre), and each centre's own codes (whose ranks
    /// can tie), in a segment of 1,100 lists of 128 centre coordinates.
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn a_new_row_goes_to_the_list_the_whole_ranking_puts_first() {
        let (n, d, clusters) = (24_000, 160, 300);
        let mut next = rng(0x2545_f491_4f6c_dd1d);
        let mut unit = move || (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
        let fall = |j: usize| 1.0 / (1.0 + j as f32 * 0.05);
        let centres: Vec<f32> = (0..clusters * d).map(|i| unit() * fall(i % d)).collect();
        let rows: Vec<f32> = (0..n * d).map(|i| centres[(i / d * 7919) % clusters * d + i % d] + 0.3 * unit() * fall(i % d)).collect();
        let ids: Vec<u64> = (0..n as u64).collect();
        let bytes = crate::build(&rows, d, &ids, &crate::BuildOptions { lists: 1100, ..Default::default() }).unwrap();
        let mut words = vec![0u64; bytes.len().div_ceil(8)];
        // SAFETY: the words hold at least bytes.len() bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
        // SAFETY: the words' bytes, 8-aligned.
        let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
        assert!(seg.lists() >= LEAD_LISTS && seg.cd > LEAD, "{} lists of {} coordinates", seg.lists(), seg.cd);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(seg.lead.get_or_init(|| Lead::of(&seg)).is_some(), x86::isa() == x86::Isa::Vnni);
        let mut routes = Vec::new();
        for i in 0..1500 {
            // a row, a row moved off its cluster, a point between two clusters
            let v: Vec<f32> = match i % 3 {
                0 => rows[(i * 104_729) % n * d..][..d].to_vec(),
                1 => rows[(i * 104_729) % n * d..][..d].iter().enumerate().map(|(j, &x)| x + unit() * fall(j)).collect(),
                _ => (0..d).map(|j| (centres[i % clusters * d + j] + centres[(i * 7 + 1) % clusters * d + j]) / 2.0).collect(),
            };
            let a: Vec<f32> = v.iter().zip(seg.mean).map(|(&x, &m)| x - m).collect();
            routes.push(seg.route(&rotate(seg.basis, &a)));
        }
        for _ in 0..500 {
            let w: Vec<i8> = (0..seg.cd).map(|_| (unit() * 127.0).round() as i8).collect();
            routes.push((w, 1e-3 * (1.0 + unit().abs())));
        }
        for l in (0..seg.lists()).step_by(7) {
            routes.push((seg.cent.codes[l * seg.cd..][..seg.cd].to_vec(), 1.0 / 127.0));
        }
        for (w, scale) in &routes {
            assert_eq!(seg.nearest_list(w, *scale), seg.nearest_whole(w, *scale), "scale {scale}, route {w:?}");
        }
    }

    /// A segment of `n` clustered rows of `d` dimensions in `lists` lists (as words, to read it from),
    /// and the rows.
    fn clustered(n: usize, d: usize, lists: usize, metric: Metric, seed: u64) -> (Vec<u64>, Vec<f32>) {
        let mut next = rng(seed);
        let mut unit = move || (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
        let fall = |j: usize| 1.0 / (1.0 + j as f32 * 0.05);
        let clusters = 300;
        let centres: Vec<f32> = (0..clusters * d).map(|i| unit() * fall(i % d)).collect();
        let rows: Vec<f32> = (0..n * d).map(|i| centres[(i / d * 7919) % clusters * d + i % d] + 0.3 * unit() * fall(i % d)).collect();
        let ids: Vec<u64> = (0..n as u64).collect();
        let bytes = crate::build(&rows, d, &ids, &crate::BuildOptions { lists, metric, ..Default::default() }).unwrap();
        let mut words = vec![0u64; bytes.len().div_ceil(8)];
        // SAFETY: the words hold at least bytes.len() bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
        (words, rows)
    }

    /// Encoding rows many at a time encodes each as encoding it alone does, bit for bit (list,
    /// codes, numbers, sketch): with and without `Lead` (1,100 lists and 300), at a dimension that is
    /// a multiple of 16 and one that is not (160 and 100), under L2 and cosine, rows that
    /// cannot be encoded among them, in batches of 1 to 40.
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn encoding_rows_many_at_a_time_is_encoding_each_alone() {
        for (d, lists, metric) in [(160, 1100, Metric::L2), (160, 1100, Metric::Cosine), (160, 300, Metric::L2), (100, 1100, Metric::L2)] {
            let (words, rows) = clustered(24_000, d, lists, metric, 0x5851_f42d_4c95_7f2d);
            // SAFETY: the words' bytes, 8-aligned.
            let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
            let mut next = rng(0x14057b7ef767814f);
            let mut vectors: Vec<Vec<f32>> = (0..300).map(|i| rows[(i * 104_729) % 24_000 * d..][..d].iter().map(|&x| x + ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4).collect()).collect();
            vectors[5] = vec![f32::NAN; d];
            vectors[17] = vec![0.0; d];
            vectors[18] = vec![1e30; d];
            let mut at = 0;
            for size in [1, 3, 16, 17, 40, 1, 32, 100, 90] {
                let batch: Vec<&[f32]> = vectors[at..at + size].iter().map(|v| &v[..]).collect();
                let many = seg.encode_many(&batch);
                assert_eq!(many.len(), size);
                for (v, m) in batch.iter().zip(&many) {
                    assert_eq!(format!("{:?}", seg.encode(v)), format!("{m:?}"), "{d} dimensions, {lists} lists, {metric:?}, a batch of {size}");
                }
                at += size;
            }
            // (not finite: none; 1e30 in every coordinate: past 1e12 from the mean under L2, of length 1 under cosine)
            assert!(seg.encode(&vectors[5]).is_none() && seg.encode(&vectors[18]).is_none() == (metric == Metric::L2));
        }
    }

    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut x = seed;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        }
    }

    /// A code: often one of the extremes or zero (and now and then -128, which no build makes but
    /// which the kernels still multiply exactly).
    fn code(next: &mut impl FnMut() -> u64) -> i8 {
        match next() % 9 {
            0 => 127,
            1 => -127,
            2 => 0,
            3 if next() % 4 == 0 => -128,
            _ => (next() % 255) as i8 as i16 as i8,
        }
    }

    /// A weight: as a code, but never -128 (a query's are rounded from at most 127 in size).
    fn weight(next: &mut impl FnMut() -> u64) -> i8 {
        match next() % 8 {
            0 => 127,
            1 => -127,
            2 => 0,
            _ => ((next() % 255) as i32 - 127) as i8,
        }
    }

    /// A float in [0, 1) with a full mantissa, so that rounding twice and once differ.
    fn unit(next: &mut impl FnMut() -> u64) -> f32 {
        (next() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Rows of 16 P random codes (one in seven all -128, one in seven all 127: the largest dot
    /// products), and numbers that make their bounds land near each other.
    fn rows_of(next: &mut impl FnMut() -> u64, n: usize, w: usize) -> (Vec<i8>, Vec<[f32; 4]>) {
        let codes: Vec<i8> = (0..n * w).map(|i| match i / w % 7 { 0 => -128, 1 => 127, _ => code(next) }).collect();
        let meta = codes.chunks_exact(w).map(|c| [c.iter().map(|&x| (x as i32).abs()).sum::<i32>() as f32, unit(next), unit(next) * 3.0, unit(next) * 0.1]).collect();
        (codes, meta)
    }

    /// A level's rows moved into records `pad` bytes longer than they need (the numbers first, then
    /// the codes, as `MAGIC_06` keeps them): the records as fours of floats, and their stride.
    fn in_records(codes: &[i8], meta: &[[f32; 4]], b: usize, pad: usize) -> (Vec<[f32; 4]>, usize) {
        let (n, rec) = (meta.len(), (16 + b + pad).next_multiple_of(16));
        let mut buf = vec![[0f32; 4]; n * rec / 16];
        for (r, m) in meta.iter().enumerate() {
            buf[r * rec / 16] = *m;
            // SAFETY: the records' floats viewed as their bytes.
            let bytes = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), buf.len() * 16) };
            bytes[r * rec + 16..][..b].copy_from_slice(crate::build::bytes_of(&codes[r * b..][..b]));
        }
        (buf, rec)
    }

    /// The level whose rows `in_records` moved.
    fn records_level(buf: &[[f32; 4]], hi: usize, bits: usize, n: usize, rec: usize) -> Level<'_> {
        let b = hi * bits / 8;
        // SAFETY: the records' floats viewed as bytes.
        let bytes: &[i8] = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<i8>(), buf.len() * 16) };
        Level { lo: 0, hi, bits, codes: &bytes[16..][..(n - 1) * rec + b], meta: &buf[..(n - 1) * rec / 16 + 1], n, stride: rec, mstride: rec / 16 }
    }

    /// A level's query: one set of weights, or two (`fine`, on a grid a few hundred times finer).
    fn query_level(next: &mut impl FnMut() -> u64, w: usize, two: bool) -> QLevel {
        let scale = 1e-4 + unit(next) * 1e-3;
        let fine_scale = if two { scale * (1.0 + unit(next)) / 300.0 } else { 0.0 };
        let fine: Vec<i8> = if two { (0..w).map(|_| weight(next)).collect() } else { Vec::new() };
        let half = if two { fine_scale / 2.0 } else { scale / 2.0 }.next_up();
        QLevel { w: (0..w).map(|_| weight(next)).collect::<Vec<i8>>().into(), scale, fine: fine.into(), fine_scale, bias: 0, fine_bias: 0, half, norm: unit(next), rest: unit(next), proof: 1.0, precise: 0.0 }
    }

    /// The machine's hand-written kernels, each on its own.
    #[cfg(target_arch = "x86_64")]
    fn kernels() -> Vec<x86::Isa> {
        [x86::Isa::Avx2, x86::Isa::Vnni].into_iter().filter(|&i| i <= x86::isa()).collect()
    }

    /// The sums of `rows` of `l` as a stream (`check::stream`: the k-th row unit k), on the
    /// machine's widest path and on the paths of a machine without AVX-512 or without VNNI, which
    /// must agree (`check::Paths`: held while they are taken).
    fn rows_sums(l: &Level, rows: impl Iterator<Item = usize> + Clone) -> check::Sums {
        let paths = check::Paths::hold();
        let [wide, narrow, no_vnni] = [(false, false), (true, false), (false, true)].map(|(narrow, no_vnni)| {
            paths.set(narrow, no_vnni);
            let mut s = check::Sums::default();
            check::stream(&mut s, rows.clone(), |r| check::row_spans(l, r, None));
            s
        });
        assert_eq!(wide, narrow, "the sums without AVX-512");
        assert_eq!(wide, no_vnni, "the sums without VNNI");
        wide
    }

    /// A kernel that adds the sums of the rows it reads (`x86::first_level`, `first_rows`,
    /// `next_level`, `rank` given a `Sums`) adds those of `rows_sums`; one that does not leaves
    /// them.
    #[cfg(target_arch = "x86_64")]
    fn kernel_sums(want: check::Sums, what: &str, run: impl FnOnce(&mut Option<&mut check::Sums>) -> bool) {
        let mut got = check::Sums::default();
        let mut sum = Some(&mut got);
        if run(&mut sum) && sum.is_none() {
            assert_eq!(got, want, "{what}: the kernel's sums");
        }
    }

    /// Runs of every length to 64: the kernels take four rows at a time, the last four of a run
    /// overlapping the ones before.
    #[cfg(miri)]
    const LENGTHS: [usize; 6] = [0, 1, 3, 4, 6, 9]; // (none, a run too short for a kernel, one whole four, and fours overlapping)
    #[cfg(not(miri))]
    const LENGTHS: [usize; 65] = {
        let mut l = [0; 65];
        let mut i = 0;
        while i < 65 {
            l[i] = i;
            i += 1;
        }
        l
    };

    /// Rows a level has where kernels read some of them.
    const ROWS: usize = if cfg!(miri) { 9 } else { 100 };

    /// Each kernel for the first level keeps exactly the rows `first_of` keeps, with the same bits.
    fn first_level_matches<const P: usize>(seed: u64, two: bool) {
        let mut next = rng(seed);
        let n = LENGTHS.iter().map(|l| l + 2).sum::<usize>();
        let (codes, meta) = rows_of(&mut next, n, 16 * P);
        let l = Level::dense(0, 16 * P, 8, &codes, &meta);
        let q = query_level(&mut next, 16 * P, two);
        let mut runs = Vec::new();
        LENGTHS.iter().fold(1, |at, &len| {
            runs.push(at..at + len);
            at + len + 2
        });
        let mut ubs: Vec<f32> = (0..n).map(|r| first_of(&l, &q, r, q.rest).0).collect();
        ubs.sort_by(f32::total_cmp);
        let cut = ubs[n / 2];
        let mut want = Vec::new();
        for r in runs.iter().flat_map(|run| run.clone()) {
            let (ub, known) = first_of(&l, &q, r, q.rest);
            if ub >= cut {
                want.push((r, ub.to_bits(), known.to_bits()));
            }
        }
        assert!(want.len() > n / 8 && want.len() < n * 7 / 8, "the cut should split the rows: {} of {n}", want.len());
        let mut got = Vec::new();
        first_level_c::<P>(&l, &runs, &q, cut, &mut |r, ub, known| got.push((r, ub.to_bits(), known.to_bits())), &mut None);
        assert_eq!(want, got, "P = {P}, two terms: {two}");
        #[cfg(target_arch = "x86_64")]
        for isa in kernels() {
            got.clear();
            assert!(x86::first_level::<P>(isa, &l, &runs, &q, cut, &mut |r, ub, known| got.push((r, ub.to_bits(), known.to_bits())), &mut None));
            assert_eq!(want, got, "P = {P}, {isa:?}, two terms: {two}");
        }
        let all = runs.iter().flat_map(|run| run.clone());
        #[cfg(target_arch = "x86_64")]
        for isa in kernels() {
            kernel_sums(rows_sums(&l, all.clone()), &format!("P = {P}, {isa:?}"), |sum| x86::first_level::<P>(isa, &l, &runs, &q, cut, &mut |_, _, _| {}, sum));
        }
        // the same rows in records
        let (buf, rec) = in_records(&codes, &meta, 16 * P, 48);
        let s = records_level(&buf, 16 * P, 8, n, rec);
        got.clear();
        first_level_c::<P>(&s, &runs, &q, cut, &mut |r, ub, known| got.push((r, ub.to_bits(), known.to_bits())), &mut None);
        assert_eq!(want, got, "P = {P}, two terms: {two}, in records");
        #[cfg(target_arch = "x86_64")]
        for isa in kernels() {
            got.clear();
            assert!(x86::first_level::<P>(isa, &s, &runs, &q, cut, &mut |r, ub, known| got.push((r, ub.to_bits(), known.to_bits())), &mut None));
            assert_eq!(want, got, "P = {P}, {isa:?}, two terms: {two}, in records");
        }
        #[cfg(target_arch = "x86_64")]
        for isa in kernels() {
            kernel_sums(rows_sums(&s, all.clone()), &format!("P = {P}, {isa:?}, in records"), |sum| x86::first_level::<P>(isa, &s, &runs, &q, cut, &mut |_, _, _| {}, sum));
        }
    }

    /// Each kernel for rows taken here and there gives exactly what `first_of` gives, row by row.
    fn first_rows_match<const P: usize>(seed: u64, two: bool) {
        let mut next = rng(seed);
        let n = ROWS;
        let (codes, meta) = rows_of(&mut next, n, 16 * P);
        let l = Level::dense(0, 16 * P, 8, &codes, &meta);
        let q = query_level(&mut next, 16 * P, two);
        for len in LENGTHS {
            let rows: Vec<usize> = (0..len).map(|_| (next() % n as u64) as usize).collect();
            let want: Vec<(usize, u32, u32)> = rows.iter().map(|&r| first_of(&l, &q, r, q.rest)).zip(&rows).map(|((ub, known), &r)| (r, ub.to_bits(), known.to_bits())).collect();
            let sums = rows_sums(&l, rows.iter().copied());
            let (buf, rec) = in_records(&codes, &meta, 16 * P, 16);
            for (l, how) in [(&l, ""), (&records_level(&buf, 16 * P, 8, n, rec), ", in records")] {
                // with the rows' sums (added after where no kernel adds them), and without
                let mut got = Vec::new();
                let mut sum = check::Sums::default();
                first_rows(l, &rows, &q, &mut |r, ub, known| got.push((r, ub.to_bits(), known.to_bits())), Some((&mut sum, 3)));
                assert_eq!(want, got, "P = {P}, {len} rows, two terms: {two}{how}");
                assert_eq!(sum, sums.shifted(3), "P = {P}, {len} rows: the sums{how}");
                got.clear();
                first_rows(l, &rows, &q, &mut |r, ub, known| got.push((r, ub.to_bits(), known.to_bits())), None);
                assert_eq!(want, got, "P = {P}, {len} rows, two terms: {two}{how}");
                #[cfg(target_arch = "x86_64")]
                for isa in kernels() {
                    got.clear();
                    assert!(x86::first_rows::<P>(isa, l, &rows, &q, &mut |r, ub, known| got.push((r, ub.to_bits(), known.to_bits())), &mut None));
                    assert_eq!(want, got, "P = {P}, {len} rows, {isa:?}, two terms: {two}{how}");
                    got.clear();
                    kernel_sums(sums, &format!("P = {P}, {len} rows, {isa:?}{how}"), |sum| x86::first_rows::<P>(isa, l, &rows, &q, &mut |r, ub, known| got.push((r, ub.to_bits(), known.to_bits())), sum));
                    assert_eq!(want, got, "P = {P}, {len} rows, {isa:?}, two terms: {two}{how}, with sums");
                }
            }
        }
    }

    /// Each kernel for the next level leaves exactly what the plain loop leaves, with the same bits.
    fn next_level_matches<const P: usize>(seed: u64, two: bool) {
        let mut next = rng(seed);
        let n = ROWS;
        let (codes, meta) = rows_of(&mut next, n, 16 * P);
        let l = Level::dense(0, 16 * P, 8, &codes, &meta);
        let q = query_level(&mut next, 16 * P, two);
        for len in LENGTHS {
            let alive: Vec<(f32, usize, f32)> = (0..len).map(|_| (0.0, (next() % n as u64) as usize, unit(&mut next) * 4.0 - 2.0)).collect();
            let dots = |r: usize| (dot(&codes[r * 16 * P..][..16 * P], &q.w), if two { dot(&codes[r * 16 * P..][..16 * P], &q.fine) } else { 0 });
            let mut ubs: Vec<f32> = alive.iter().map(|&(_, r, known)| grow(&l, &q, r, known, dots(r).0, dots(r).1).0).collect();
            ubs.sort_by(f32::total_cmp);
            let cut = ubs.get(len / 2).copied().unwrap_or(0.0);
            let bits = |a: &[(f32, usize, f32)]| a.iter().map(|&(u, r, k)| (u.to_bits(), r, k.to_bits())).collect::<Vec<_>>();
            let mut want = alive.clone();
            next_level_with(&l, &q, cut, &mut want, dots);
            let sums = rows_sums(&l, alive.iter().map(|a| a.1));
            let (buf, rec) = in_records(&codes, &meta, l.bytes(), 32);
            for (l, how) in [(&l, ""), (&records_level(&buf, 16 * P, l.bits, n, rec), ", in records")] {
                // with the rows' sums (added first where no kernel adds them), and without
                let mut got = alive.clone();
                let mut sum = check::Sums::default();
                next_level(l, &q, cut, &mut got, Some((&mut sum, 5)));
                assert_eq!(bits(&want), bits(&got), "P = {P}, {len} rows, two terms: {two}{how}");
                assert_eq!(sum, sums.shifted(5), "P = {P}, {len} rows: the sums{how}");
                let mut got = alive.clone();
                next_level(l, &q, cut, &mut got, None);
                assert_eq!(bits(&want), bits(&got), "P = {P}, {len} rows, two terms: {two}{how}");
                #[cfg(target_arch = "x86_64")]
                for isa in kernels() {
                    let mut got = alive.clone();
                    assert!(x86::next_level::<P>(isa, l, &q, cut, &mut got, &mut None));
                    assert_eq!(bits(&want), bits(&got), "P = {P}, {len} rows, {isa:?}, two terms: {two}{how}");
                    let mut got = alive.clone();
                    kernel_sums(sums, &format!("P = {P}, {len} rows, {isa:?}{how}"), |sum| x86::next_level::<P>(isa, l, &q, cut, &mut got, sum));
                    assert_eq!(bits(&want), bits(&got), "P = {P}, {len} rows, {isa:?}, two terms: {two}{how}, with sums");
                }
            }
        }
    }

    /// Reading a level at the largest `rest` and cutting each row at its own keeps the rows, to
    /// the bits, that reading each row with its own set of the query's levels does.
    fn next_level_leaning_matches<const P: usize>(seed: u64, two: bool) {
        let mut next = rng(seed);
        let n = ROWS;
        let (codes, meta) = rows_of(&mut next, n, 16 * P);
        let l = Level::dense(0, 16 * P, 8, &codes, &meta);
        let q = query_level(&mut next, 16 * P, two);
        // (a third of the rows' lists lean, each by its own amount)
        let rests: Vec<f32> = (0..n).map(|_| if next() % 3 == 0 { q.rest + unit(&mut next) } else { q.rest }).collect();
        let most = rests.iter().fold(q.rest, |m, &r| m.max(r));
        let own = |r: usize| QLevel { rest: rests[r], ..q.clone() };
        for len in LENGTHS {
            let alive: Vec<(f32, usize, f32)> = (0..len).map(|_| (0.0, (next() % n as u64) as usize, unit(&mut next) * 4.0 - 2.0)).collect();
            let dots = |r: usize| (dot(&codes[r * 16 * P..][..16 * P], &q.w), if two { dot(&codes[r * 16 * P..][..16 * P], &q.fine) } else { 0 });
            let mut ubs: Vec<f32> = alive.iter().map(|&(_, r, known)| grow(&l, &own(r), r, known, dots(r).0, dots(r).1).0).collect();
            ubs.sort_by(f32::total_cmp);
            let cut = ubs.get(len / 2).copied().unwrap_or(0.0);
            let bits = |a: &[(f32, usize, f32)]| a.iter().map(|&(u, r, k)| (u.to_bits(), r, k.to_bits())).collect::<Vec<_>>();
            let mut want = Vec::new();
            for &(_, r, known) in &alive {
                let (ub, known) = grow(&l, &own(r), r, known, dots(r).0, dots(r).1);
                if ub >= cut {
                    want.push((ub, r, known));
                }
            }
            let mut got = alive.clone();
            next_level_leaning(&l, &q, most, |r| rests[r], cut, &mut got, None);
            assert_eq!(bits(&want), bits(&got), "P = {P}, {len} rows, two terms: {two}");
        }
    }

    /// Each kernel ranks centres to the same bits as the plain formula, any number of centres.
    fn rank_matches<const P: usize>(seed: u64, _two: bool) {
        let mut next = rng(seed);
        for len in LENGTHS {
            let (codes, meta) = rows_of(&mut next, len, 16 * P);
            let cent = Level::dense(0, 16 * P, 8, &codes, &meta);
            let (w, scale): (Vec<i8>, f32) = ((0..16 * P).map(|_| weight(&mut next)).collect(), unit(&mut next) * 1e-2);
            let want: Vec<u32> = (0..len).map(|i| (scale * dot(&codes[i * 16 * P..][..16 * P], &w) as f32 - meta[i][3]).to_bits()).collect();
            let mut out = vec![0f32; len];
            rank_c::<P>(&cent, &w, scale, &mut out, &mut None);
            assert_eq!(want, out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "P = {P}, {len} centres");
            #[cfg(target_arch = "x86_64")]
            for isa in kernels() {
                let mut out = vec![f32::NAN; len];
                if x86::rank::<P>(isa, &cent, &w, scale, &mut out, &mut None) {
                    assert_eq!(want, out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "P = {P}, {len} centres, {isa:?}");
                } else {
                    assert!(len < 4, "a kernel for {len} centres");
                }
                kernel_sums(rows_sums(&cent, 0..len), &format!("P = {P}, {len} centres, {isa:?}"), |sum| x86::rank::<P>(isa, &cent, &w, scale, &mut out, sum));
            }
            // Some of the centres, in any order and some twice: each as `rank` has it, negated.
            let some: Vec<usize> = (0..len + len / 3).map(|_| next() as usize % len.max(1)).filter(|_| len > 0).collect();
            let negated = |order: &[(f32, usize)]| order.iter().map(|o| ((-o.0).to_bits(), o.1)).collect::<Vec<_>>();
            let wanted: Vec<(u32, usize)> = some.iter().map(|&c| (want[c], c)).collect();
            let mut order: Vec<(f32, usize)> = some.iter().map(|&c| (f32::NAN, c)).collect();
            rank_some(&cent, &w, scale, &mut order);
            assert_eq!(wanted, negated(&order), "P = {P}, {} of {len} centres", some.len());
            #[cfg(target_arch = "x86_64")]
            for isa in kernels() {
                let mut order: Vec<(f32, usize)> = some.iter().map(|&c| (f32::NAN, c)).collect();
                assert!(x86::rank_some::<P>(isa, &cent, &w, scale, &mut order), "a kernel for some centres");
                assert_eq!(wanted, negated(&order), "P = {P}, {} of {len} centres, {isa:?}", some.len());
            }
        }
    }

    /// `list_of` finds each row's list from any list at or before it, empty lists among them (at
    /// the start, in runs, at the end), as a plain search does.
    #[test]
    fn a_rows_list_is_found_from_any_list_before_it() {
        let mut next = rng(0x5851_f42d_4c95_7f2d);
        for &lists in if cfg!(miri) { &[1usize, 2, 7][..] } else { &[1, 2, 3, 7, 64, 300] } {
            for empty_one_in in [1000u64, 3, 2] {
                // (a list is empty one time in `empty_one_in`, and holds up to 5 rows otherwise)
                let mut off = vec![0u64];
                for _ in 0..lists {
                    let len = if next() % empty_one_in == 0 { 0 } else { next() % 6 };
                    off.push(off[off.len() - 1] + len);
                }
                let rows = off[lists] as usize;
                for r in 0..rows {
                    let want = (0..lists).find(|&i| off[i + 1] > r as u64).unwrap();
                    for from in 0..=want {
                        assert_eq!(list_of(&off, from, r), want, "row {r} from list {from} of {lists}");
                    }
                }
            }
        }
    }

    /// `next_set` finds the first set bit at or after a row and before an end, across words.
    #[test]
    fn the_next_set_bit_is_found_across_words() {
        let mut next = rng(0x1405_7b7e_f767_814f);
        for one_in in [1u64, 3, 50, 1000] {
            let n = if cfg!(miri) { 70usize } else { 700 };
            let bits: Vec<u64> = (0..n.div_ceil(64)).map(|_| (0..64).fold(0u64, |w, b| w | ((next() % one_in == 0) as u64) << b)).collect();
            let set = |r: usize| bits[r / 64] >> (r % 64) & 1 == 1;
            for from in (0..n).step_by(7) {
                for end in [from, from + 1, from + 63, from + 64, from + 200, n].into_iter().filter(|&e| e <= n && e >= from) {
                    assert_eq!(next_set(&bits, from, end), (from..end).find(|&r| set(r)), "from {from} to {end}, one bit in {one_in}");
                }
            }
        }
    }

    /// A test for each kind of level kernel, over the piece counts P it is compiled for (under Miri
    /// three: one piece, pieces past a whole register, and whole registers).
    macro_rules! level_kernels {
        ($($name:ident, $f:ident: $($p:literal)*, under Miri $($q:literal)*;)*) => { $(
            #[test]
            fn $name() {
                #[cfg(not(miri))]
                { $($f::<$p>(0x2545_f491_4f6c_dd1d ^ $p, false); $f::<$p>(0x2545_f491_4f6c_dd1d ^ $p ^ 0x100, true);)* }
                #[cfg(miri)]
                { $($f::<$q>(0x2545_f491_4f6c_dd1d ^ $q, false); $f::<$q>(0x2545_f491_4f6c_dd1d ^ $q ^ 0x100, true);)* }
            }
        )* };
    }
    const _: () = assert!(FIRST_PIECES.len() == 12 && FIRST_PIECES[11] == 24);
    level_kernels! {
        the_first_level_kernels_match_the_plain_loop, first_level_matches: 1 2 3 4 5 6 7 8 10 12 16 24, under Miri 1 3 8;
        the_first_level_kernels_match_the_plain_loop_on_picked_rows, first_rows_match: 1 2 3 4 5 6 7 8 10 12 16 24, under Miri 1 3 8;
        the_next_level_kernels_match_the_plain_loop, next_level_matches: 1 2 3 4 5 6 7 8 10 12 16 24 32, under Miri 1 3 8;
        the_next_level_leaning_matches_each_rows_own, next_level_leaning_matches: 1 2 4 8 24, under Miri 1;
        the_ranking_kernels_match_the_plain_loop, rank_matches: 1 2 3 4 5 6 7 8, under Miri 1 3 8;
        the_next_level_kernels_of_four_bits_match_the_plain_loop, next_level4_matches: 2 4 6 8 10 12 16 24 32, under Miri 2 6;
    }

    /// Rows of a level of 4 bits, 16 P coordinates (8 P bytes) a row: every nibble from 0 (-8, which
    /// no build writes but the kernels must still read exactly) to 15 (7); one row in seven all of
    /// 0, one in seven all of 15 (the largest dot products of either sign), and the rest at random
    /// with the extremes often. The numbers as `rows_of` makes them.
    fn rows4_of(next: &mut impl FnMut() -> u64, n: usize, p: usize) -> (Vec<i8>, Vec<[f32; 4]>) {
        let codes: Vec<i8> = (0..n * 16 * p)
            .map(|i| match i / (16 * p) % 7 {
                0 => -8,
                1 => 7,
                _ => match next() % 5 {
                    0 => 7,
                    1 => -7,
                    2 if next() % 3 == 0 => -8,
                    _ => (next() % 15) as i8 - 7,
                },
            })
            .collect();
        let meta = codes.chunks_exact(16 * p).map(|c| [c.iter().map(|&x| (x as i32).abs()).sum::<i32>() as f32, unit(next), unit(next) * 3.0, unit(next) * 0.1]).collect();
        let mut packed = vec![0u8; n * 8 * p];
        codes.chunks_exact(16 * p).zip(packed.chunks_exact_mut(8 * p)).for_each(|(c, o)| pack4(c, o));
        (packed.into_iter().map(|b| b as i8).collect(), meta)
    }

    /// Each kernel for a level of 4 bits leaves exactly what the plain loop leaves on the codes
    /// unpacked, with the same bits.
    fn next_level4_matches<const P: usize>(seed: u64, two: bool) {
        let mut next = rng(seed);
        let n = ROWS;
        let (codes, meta) = rows4_of(&mut next, n, P);
        let l = Level::dense(0, 16 * P, 4, &codes, &meta);
        let q = QLevel { bias: 0, fine_bias: 0, ..query_level(&mut next, 16 * P, two) };
        let q = QLevel { bias: nibble_bias(&q.w), fine_bias: nibble_bias(&q.fine), ..q };
        let mut unpacked = vec![0i8; n * 16 * P];
        codes.chunks_exact(8 * P).zip(unpacked.chunks_exact_mut(16 * P)).for_each(|(c, o)| unpack4(c, o));
        for len in LENGTHS {
            let alive: Vec<(f32, usize, f32)> = (0..len).map(|_| (0.0, (next() % n as u64) as usize, unit(&mut next) * 4.0 - 2.0)).collect();
            // (the plain int8 product of the codes unpacked: what the packed ones must give)
            let dots = |r: usize| (dot(&unpacked[r * 16 * P..][..16 * P], &q.w), if two { dot(&unpacked[r * 16 * P..][..16 * P], &q.fine) } else { 0 });
            for &(_, r, _) in &alive {
                assert_eq!(dots(r), level_dots(&l, &q, r), "P = {P}, row {r}");
                assert_eq!(dots(r).0, dot4(&codes[r * 8 * P..][..8 * P], &q.w, q.bias), "P = {P}, row {r}");
            }
            let mut ubs: Vec<f32> = alive.iter().map(|&(_, r, known)| grow(&l, &q, r, known, dots(r).0, dots(r).1).0).collect();
            ubs.sort_by(f32::total_cmp);
            let cut = ubs.get(len / 2).copied().unwrap_or(0.0);
            let bits = |a: &[(f32, usize, f32)]| a.iter().map(|&(u, r, k)| (u.to_bits(), r, k.to_bits())).collect::<Vec<_>>();
            let mut want = alive.clone();
            next_level_with(&l, &q, cut, &mut want, dots);
            let sums = rows_sums(&l, alive.iter().map(|a| a.1));
            let (buf, rec) = in_records(&codes, &meta, l.bytes(), 32);
            for (l, how) in [(&l, ""), (&records_level(&buf, 16 * P, l.bits, n, rec), ", in records")] {
                // with the rows' sums (added first where no kernel adds them), and without
                let mut got = alive.clone();
                let mut sum = check::Sums::default();
                next_level(l, &q, cut, &mut got, Some((&mut sum, 5)));
                assert_eq!(bits(&want), bits(&got), "P = {P}, {len} rows, two terms: {two}{how}");
                assert_eq!(sum, sums.shifted(5), "P = {P}, {len} rows: the sums{how}");
                let mut got = alive.clone();
                next_level(l, &q, cut, &mut got, None);
                assert_eq!(bits(&want), bits(&got), "P = {P}, {len} rows, two terms: {two}{how}");
                #[cfg(target_arch = "x86_64")]
                for isa in kernels() {
                    let mut got = alive.clone();
                    assert!(x86::next_level::<P>(isa, l, &q, cut, &mut got, &mut None));
                    assert_eq!(bits(&want), bits(&got), "P = {P}, {len} rows, {isa:?}, two terms: {two}{how}");
                    let mut got = alive.clone();
                    kernel_sums(sums, &format!("P = {P}, {len} rows, {isa:?}{how}"), |sum| x86::next_level::<P>(isa, l, &q, cut, &mut got, sum));
                    assert_eq!(bits(&want), bits(&got), "P = {P}, {len} rows, {isa:?}, two terms: {two}{how}, with sums");
                }
            }
        }
    }

    /// Packing and unpacking a level's codes of 4 bits gives them back, every value in every place.
    #[test]
    fn codes_of_four_bits_pack_and_unpack() {
        for &w in if cfg!(miri) { &[32, 96][..] } else { &[32, 64, 96, 128, 256, 384] } {
            let codes: Vec<i8> = (0..w).map(|i| ((i * 7 + i / 16) % 16) as i8 - 8).collect();
            let mut packed = vec![0u8; w / 2];
            pack4(&codes, &mut packed);
            let mut back = vec![0i8; w];
            unpack4(&packed.iter().map(|&b| b as i8).collect::<Vec<_>>(), &mut back);
            assert_eq!(codes, back, "{w} coordinates");
            // the first half in the low nibbles, in order (what the kernels and `dot4` read)
            assert!(packed.iter().enumerate().all(|(i, &b)| (b & 15) as i32 - NIBBLE == codes[i] as i32 && (b >> 4) as i32 - NIBBLE == codes[w / 2 + i] as i32));
        }
    }

    /// The row-at-a-time kernels give the plain loops' numbers: the same integer, and the same f32s
    /// bit for bit (weights of every size, so that rounding once or twice would show).
    #[test]
    fn the_row_kernels_match_the_plain_ones() {
        let mut next = rng(0x6a09_e667_f3bc_c908);
        // (under Miri: a width of each remainder the kernels take apart, and few cases of each)
        let few = |n: usize, under_miri: usize| if cfg!(miri) { under_miri } else { n };
        for &w in if cfg!(miri) { &[16, 32, 80][..] } else { &[16, 32, 48, 128, 144, 256, 400, 640, 656, 768] } {
            for _ in 0..few(50, 1) {
                let a: Vec<i8> = (0..w).map(|_| code(&mut next)).collect();
                let b: Vec<i8> = (0..w).map(|_| code(&mut next)).collect();
                let want = dot(&a, &b);
                assert_eq!(want, a.iter().zip(&b).map(|(&x, &y)| x as i32 * y as i32).sum::<i32>(), "{w} coordinates");
                assert_eq!(dot_row(&a, &b), want, "{w} coordinates");
                #[cfg(target_arch = "x86_64")]
                for isa in kernels() {
                    assert_eq!(x86::dot(isa, &a, &b), Some(want), "{w} coordinates, {isa:?}");
                }
            }
            // the extremes: every product as large as it gets, of either sign
            for (x, y) in [(-128i8, -128i8), (-128, 127), (127, 127), (-128, -127)] {
                let (a, b) = (vec![x; w], vec![y; w]);
                let want = w as i32 * x as i32 * y as i32;
                assert_eq!((dot(&a, &b), dot_row(&a, &b)), (want, want), "{w} coordinates of {x} and {y}");
                #[cfg(target_arch = "x86_64")]
                for isa in kernels() {
                    assert_eq!(x86::dot(isa, &a, &b), Some(want), "{w} coordinates of {x} and {y}, {isa:?}");
                }
            }
        }
        // a row of a level of 4 bits against the codes unpacked, at every width the kernels take
        // apart differently (64 bytes at a time, 32, 16 and masked), and at the extremes
        for &h in if cfg!(miri) { &[16, 32, 80][..] } else { &[16, 32, 48, 64, 80, 96, 112, 128, 144, 192, 256, 320] } {
            for case in 0..few(60, 4) {
                let codes: Vec<i8> = (0..2 * h).map(|_| match case % 4 { 0 => -8, 1 => 7, _ => (next() % 16) as i8 - 8 }).collect();
                // (weights of -128 too, which no query makes: the packed kernels multiply them exactly)
                let w: Vec<i8> = (0..2 * h).map(|_| match case % 8 { 0 | 1 => if next() % 2 == 0 { 127 } else { -127 }, 2 => -128, _ => weight(&mut next) }).collect();
                let mut packed = vec![0u8; h];
                pack4(&codes, &mut packed);
                let packed: Vec<i8> = packed.into_iter().map(|b| b as i8).collect();
                let want = dot(&codes, &w);
                assert_eq!(dot4(&packed, &w, nibble_bias(&w)), want, "{h} bytes");
                assert_eq!(dot_row4(&packed, &w, nibble_bias(&w)), want, "{h} bytes");
                #[cfg(target_arch = "x86_64")]
                for isa in kernels() {
                    assert_eq!(x86::dot4(isa, &packed, &w, nibble_bias(&w)), Some(want), "{h} bytes, {isa:?}");
                }
            }
        }
        // every level of a row at once, for levels of several shapes
        for widths in if cfg!(miri) { vec![vec![16], vec![16, 32, 48, 16, 32, 16, 16, 32]] } else { vec![vec![16], vec![128, 128, 256, 144], vec![16, 32, 48, 64, 80, 96, 112, 128], vec![384, 384]] } {
            let (n, dp) = (few(5, 2), widths.iter().sum::<usize>());
            let mut lo = 0;
            let parts: Vec<(usize, usize, Vec<i8>, Vec<[f32; 4]>)> = widths
                .iter()
                .map(|&w| {
                    lo += w;
                    (lo - w, lo, (0..n * w).map(|_| code(&mut next)).collect(), vec![[0f32; 4]; n])
                })
                .collect();
            let levels: Vec<Level> = parts.iter().map(|(lo, hi, codes, meta)| Level::dense(*lo, *hi, 8, codes, meta)).collect();
            for _ in 0..few(20, 1) {
                let weights: Vec<f32> = (0..dp).map(|_| (unit(&mut next) * 2.0 - 1.0) * f32::powi(2.0, (next() % 40) as i32 - 30)).collect();
                for r in 0..n {
                    let want: Vec<u32> = levels.iter().map(|l| dot_codes(l.row(r), &weights[l.lo..l.hi]).to_bits()).collect();
                    let mut got = [f32::NAN; crate::MAX_LEVELS];
                    level_sums(&levels, r, &weights, &mut got);
                    assert_eq!(want, got[..levels.len()].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "levels {widths:?}");
                    #[cfg(target_arch = "x86_64")]
                    for isa in kernels() {
                        let mut got = [f32::NAN; crate::MAX_LEVELS];
                        assert!(x86::level_sums(isa, &levels, r, &weights, &mut got));
                        assert_eq!(want, got[..levels.len()].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "levels {widths:?}, {isa:?}");
                    }
                }
            }
        }
        // ... and with levels of 4 bits among them: as their codes unpacked
        for shape in if cfg!(miri) { vec![vec![(16, 8), (32, 4), (64, 4), (32, 8)], vec![(32, 8), (32, 4)]] } else { vec![vec![(128, 8), (128, 8), (256, 4)], vec![(16, 8), (32, 4), (64, 4), (96, 4), (32, 8), (160, 4), (128, 4), (48, 8)], vec![(128, 8), (384, 4)], vec![(32, 8), (32, 4)]] } {
            let (n, dp) = (few(5, 2), shape.iter().map(|s| s.0).sum::<usize>());
            let mut lo = 0;
            let parts: Vec<(usize, usize, usize, Vec<i8>, Vec<i8>, Vec<[f32; 4]>)> = shape
                .iter()
                .map(|&(w, bits)| {
                    lo += w;
                    let codes: Vec<i8> = (0..n * w).map(|_| if bits == 4 { (next() % 16) as i8 - 8 } else { code(&mut next) }).collect();
                    let stored = if bits == 4 {
                        let mut packed = vec![0u8; n * w / 2];
                        codes.chunks_exact(w).zip(packed.chunks_exact_mut(w / 2)).for_each(|(c, o)| pack4(c, o));
                        packed.into_iter().map(|b| b as i8).collect()
                    } else {
                        codes.clone()
                    };
                    (lo - w, lo, bits, codes, stored, vec![[0f32; 4]; n])
                })
                .collect();
            let levels: Vec<Level> = parts.iter().map(|(lo, hi, bits, _, stored, meta)| Level::dense(*lo, *hi, *bits, stored, meta)).collect();
            // the same rows in records: each row's numbers for every level, then its codes
            let rec = crate::record_bytes(levels.iter().map(|l| l.bytes()));
            let mut buf = vec![[0f32; 4]; n * rec / 16];
            {
                // SAFETY: the records' floats viewed as their bytes.
                let bytes = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), buf.len() * 16) };
                for r in 0..n {
                    let mut at = r * rec + 16 * levels.len();
                    for l in &levels {
                        bytes[at..][..l.bytes()].copy_from_slice(crate::build::bytes_of(l.row(r)));
                        at += l.bytes();
                    }
                }
            }
            // SAFETY: as above.
            let all: &[i8] = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<i8>(), buf.len() * 16) };
            let mut code_at = 16 * levels.len();
            let in_records: Vec<Level> = levels.iter().enumerate().map(|(i, l)| {
                let codes = &all[code_at..][..(n - 1) * rec + l.bytes()];
                code_at += l.bytes();
                Level { lo: l.lo, hi: l.hi, bits: l.bits, codes, meta: &buf[i..][..(n - 1) * rec / 16 + 1], n, stride: rec, mstride: rec / 16 }
            }).collect();
            for _ in 0..few(20, 1) {
                let weights: Vec<f32> = (0..dp).map(|_| (unit(&mut next) * 2.0 - 1.0) * f32::powi(2.0, (next() % 40) as i32 - 30)).collect();
                for r in 0..n {
                    let want: Vec<u32> = parts.iter().map(|(lo, hi, _, codes, ..)| dot_codes(&codes[r * (hi - lo)..][..hi - lo], &weights[*lo..*hi]).to_bits()).collect();
                    let mut got = [f32::NAN; crate::MAX_LEVELS];
                    level_sums(&levels, r, &weights, &mut got);
                    assert_eq!(want, got[..levels.len()].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "levels {shape:?}");
                    #[cfg(target_arch = "x86_64")]
                    for isa in kernels() {
                        let mut got = [f32::NAN; crate::MAX_LEVELS];
                        assert!(x86::level_sums(isa, &levels, r, &weights, &mut got));
                        assert_eq!(want, got[..levels.len()].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "levels {shape:?}, {isa:?}");
                        assert!(x86::level_sums(isa, &in_records, r, &weights, &mut got));
                        assert_eq!(want, got[..levels.len()].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "levels {shape:?}, {isa:?}, in records");
                    }
                    level_sums(&in_records, r, &weights, &mut got);
                    assert_eq!(want, got[..levels.len()].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "levels {shape:?}, in records");
                }
            }
        }
    }

    /// What `int8_weights` claims: every weight is within `half` of scale w + fine scale fine, so
    /// for any codes <weights, code> is within half sum |code| of the two dot products; a level one
    /// weight dominates gets the second set, and its rounding shrinks some 250-fold.
    #[test]
    fn int8_weights_bound_what_they_leave() {
        let mut next = rng(0x9e37_79b9_7f4a_7c15);
        for case in 0..if cfg!(miri) { 4 } else { 400 } {
            let (n, dominated) = ([16, 32, 128, 144][case % 4], case % 3 == 0);
            let size = f64::powi(2.0, (next() % 60) as i32 - 40);
            let mut w: Vec<f64> = (0..n).map(|_| (unit(&mut next) as f64 * 2.0 - 1.0) * size).collect();
            if dominated {
                w[(next() % n as u64) as usize] = 500.0 * size * if next() % 2 == 0 { 1.0 } else { -1.0 };
            }
            let (coarse, scale, fine, fine_scale, half) = int8_weights(&w);
            assert_eq!(fine.is_empty(), !dominated, "case {case}");
            assert!(!coarse.contains(&i8::MIN) && !fine.contains(&i8::MIN));
            let fine_of = |j: usize| fine.get(j).map_or(0.0, |&f| fine_scale as f64 * f as f64);
            for (j, &x) in w.iter().enumerate() {
                assert!((x - scale as f64 * coarse[j] as f64 - fine_of(j)).abs() <= half as f64, "case {case}, weight {j}");
            }
            if dominated {
                assert!((half as f64) < scale as f64 / 2.0 / 200.0, "case {case}: {half} against a first grid of {scale}");
            }
            for _ in 0..20 {
                let codes: Vec<i8> = (0..n).map(|_| code(&mut next)).collect();
                let off: f64 = w.iter().zip(&codes).enumerate().map(|(j, (&x, &c))| (x - scale as f64 * coarse[j] as f64 - fine_of(j)) * c as f64).sum();
                let l1: f64 = codes.iter().map(|&c| (c as f64).abs()).sum();
                assert!(off.abs() <= half as f64 * l1, "case {case}");
            }
        }
    }

    /// The hand-written rotation gives the plain one's bits: the same sums in the same order.
    #[test]
    fn the_rotation_kernel_matches_the_plain_one() {
        let mut next = rng(0x853c_49e6_748f_ea9b);
        for &(d, dp) in if cfg!(miri) { &[(16, 16), (20, 32), (37, 48)][..] } else { &[(16, 16), (20, 32), (48, 48), (100, 112), (768, 768)] } {
            let basis: Vec<f32> = (0..dp * d).map(|_| unit(&mut next) * 2.0 - 1.0).collect();
            let a: Vec<f32> = (0..d).map(|_| unit(&mut next) * 2.0 - 1.0).collect();
            let want: Vec<u64> = basis.chunks_exact(d).map(|row| (dot_f32(row, &a) as f64).to_bits()).collect();
            assert_eq!(want, rotate(&basis, &a).iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "d = {d}");
            #[cfg(target_arch = "x86_64")]
            for isa in kernels() {
                assert_eq!(want, x86::rotate(isa, &basis, &a).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "d = {d}, {isa:?}");
            }
        }
    }

    /// The hand-written rotations of the f16 copy give the plain one's bits, and the copy's
    /// `sigma` is no less than any entry's rounding over sqrt 3.
    #[test]
    fn the_half_rotation_kernels_match_the_plain_one() {
        let mut next = rng(0x2545_f491_4f6c_dd1d);
        for &(d, dp) in if cfg!(miri) { &[(16, 16), (20, 32)][..] } else { &[(16, 16), (20, 32), (48, 48), (100, 112), (768, 768), (1000, 1008)] } {
            // entries of a unit row's size, a few large, a few tiny (f16 subnormals) and zeros
            let basis: Vec<f32> = (0..dp * d)
                .map(|i| match i % 97 {
                    0 => 0.0,
                    1 => (unit(&mut next) - 0.5) * 1e-5,
                    2 => unit(&mut next) * 2.0 - 1.0,
                    _ => (unit(&mut next) * 2.0 - 1.0) / (d as f32).sqrt(),
                })
                .collect();
            let a: Vec<f32> = (0..d).map(|_| unit(&mut next) * 2.0 - 1.0).collect();
            let half = HalfBasis::of(&basis, d).unwrap();
            for (&x, &h) in basis.iter().zip(&half.bits) {
                // (a tie is off by all of half a spacing: sigma sqrt 3 itself, to the f64 rounding of both)
                assert!(((x - from_half(h)).abs() as f64) <= half.sigma * 3f64.sqrt() * (1.0 + 1e-12), "{x} as {}", from_half(h));
            }
            let want: Vec<u64> = rotate_half_plain(&half.bits, &a).iter().map(|x| x.to_bits()).collect();
            #[cfg(target_arch = "x86_64")]
            for isa in kernels().into_iter().filter(|&isa| x86::has_rotate_half(isa)) {
                assert_eq!(want, x86::rotate_half(isa, &half.bits, &a).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "d = {d}, {isa:?}");
            }
            if let Some(got) = half.rotate(&a) {
                assert_eq!(want, got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "d = {d}");
            }
        }
        assert!(HalfBasis::of(&[0.5, 2.5], 2).is_none() && HalfBasis::of(&[0.5, f32::NAN], 2).is_none());
    }

    /// `bytes` in a buffer aligned to 8 (with 8 bytes to spare after them), as a segment's are.
    fn aligned(bytes: &[u8]) -> Vec<u64> {
        let mut words = vec![0u64; bytes.len().div_ceil(8) + 1];
        // SAFETY: the words hold the bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
        words
    }

    /// The int16 copy's section reads back as it was made: the same codes, scales and bound;
    /// one of another length, or not aligned to 8, is refused.
    #[test]
    fn the_short_basis_section_reads_back_as_made() {
        let mut next = rng(0xbb67_ae85_84ca_a73b);
        for &(d, dp) in if cfg!(miri) { &[(16, 16), (12, 16)][..] } else { &[(24, 32), (64, 64), (100, 112)] } {
            let basis: Vec<f32> = (0..dp * d).map(|i| if i / d >= d { 0.0 } else { (unit(&mut next) * 2.0 - 1.0) / (d as f32).sqrt() }).collect();
            let made = ShortMade::of(&basis, d).unwrap();
            let bytes = made.section();
            assert_eq!(bytes.len(), short_section_bytes(dp, d));
            let words = aligned(&bytes);
            // SAFETY: the words' bytes.
            let all: &[u8] = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), 8 * words.len()) };
            let view = ShortBasis::view(&all[..bytes.len()], dp, d).unwrap();
            assert!(view.codes == &made.codes[..] && view.scale == &made.scale[..] && view.error.to_bits() == made.error.to_bits() && view.sane(), "d = {d}");
            assert!(ShortBasis::view(&all[..bytes.len() + 8], dp, d).is_err() && ShortBasis::view(&all[..bytes.len() - 2], dp, d).is_err(), "d = {d}: another length");
            assert!(ShortBasis::view(&all[4..bytes.len() + 4], dp, d).is_err(), "d = {d}: not aligned");
            let mut bad = words.clone();
            bad[0] = f64::NAN.to_bits();
            // SAFETY: as above.
            assert!(!ShortBasis::view(unsafe { &std::slice::from_raw_parts(bad.as_ptr().cast::<u8>(), 8 * bad.len())[..bytes.len()] }, dp, d).unwrap().sane());
        }
    }

    /// The hand-written rotations of the int16 copy give the plain one's bits; every entry is
    /// within half its row's scale; and the proved bound on |E| is above |E| (from an SVD) and
    /// within 5% of it.
    #[test]
    fn the_short_rotation_kernels_match_the_plain_one_and_its_bound_holds() {
        let mut next = rng(0x6a09_e667_f3bc_c908);
        for &(d, dp) in if cfg!(miri) { &[(16, 16), (20, 32)][..] } else { &[(16, 16), (20, 32), (48, 48), (100, 112), (200, 208), (768, 512), (768, 768), (1000, 1008)] } {
            // entries of a unit row's size, a few large, a few tiny and zeros, and the padding
            // rows past d all zeros (as a built basis has them)
            let basis: Vec<f32> = (0..dp * d)
                .map(|i| match (i / d >= d, i % 97) {
                    (true, _) | (_, 0) => 0.0,
                    (_, 1) => (unit(&mut next) - 0.5) * 1e-5,
                    (_, 2) => (unit(&mut next) * 2.0 - 1.0) * 0.5,
                    _ => (unit(&mut next) * 2.0 - 1.0) / (d as f32).sqrt(),
                })
                .collect();
            let a: Vec<f32> = (0..d).map(|_| unit(&mut next) * 2.0 - 1.0).collect();
            let short = ShortMade::of(&basis, d).unwrap();
            let mut e = vec![0f64; dp * d];
            for (r, row) in basis.chunks_exact(d).enumerate() {
                let s = short.scale[r] as f64;
                for (j, &x) in row.iter().enumerate() {
                    let off = x as f64 - s * short.codes[r * d + j] as f64;
                    assert!(off.abs() <= s / 2.0 * (1.0 + 1e-9) + 1e-300, "d = {d}: {x} as {} x {s}", short.codes[r * d + j]);
                    e[r * d + j] = off;
                }
            }
            // (faer's SVD is not for Miri, which checks the kernels and not the bound)
            #[cfg(not(miri))]
            {
                let svd = faer::MatRef::from_row_major_slice(&e, dp, d).singular_values().unwrap();
                let true_norm = svd.iter().fold(0f64, |m, &x| m.max(x));
                assert!(short.error >= true_norm, "d = {d}: bound {} below |E| = {true_norm}", short.error);
                assert!(short.error <= true_norm * 1.05, "d = {d}: bound {} against |E| = {true_norm}", short.error);
            }
            let want: Vec<u64> = rotate_short_plain(&short.codes, &short.scale, &a).iter().map(|x| x.to_bits()).collect();
            #[cfg(target_arch = "x86_64")]
            for isa in kernels().into_iter().filter(|&isa| x86::has_rotate_short(isa)) {
                assert_eq!(want, x86::rotate_short(isa, &short.codes, &short.scale, &a).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "d = {d}, {isa:?}");
            }
            let section = short.section();
            let words = aligned(&section);
            // SAFETY: the words' bytes.
            let stored = ShortBasis::view(unsafe { &std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), 8 * words.len())[..section.len()] }, dp, d).unwrap();
            if let Some(got) = stored.rotate(&a) {
                assert_eq!(want, got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "d = {d}");
            }
            // and A from the copy is within what the scan charges for it, of A in f64
            let exact: Vec<f64> = basis.chunks_exact(d).map(|row| row.iter().zip(&a).map(|(&b, &x)| b as f64 * x as f64).sum()).collect();
            let an = a.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
            let (rel, abs) = rotation_error(d, dp, 0.0);
            let off = exact.iter().zip(rotate_short_plain(&short.codes, &short.scale, &a)).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt();
            // (rows here are not unit: charge the longest)
            let longest = basis.chunks_exact(d).map(|r| r.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt()).fold(0f64, f64::max);
            assert!(off <= rel * longest * an + abs + short.error * an, "d = {d}: A off by {off}");
        }
        assert!(ShortMade::of(&[0.5, f32::NAN], 2).is_none() && ShortMade::of(&[0.5, f32::INFINITY], 2).is_none());
        let zeros = ShortMade::of(&[0.0; 64], 16).unwrap();
        assert_eq!(zeros.error, 0.0);
    }

    /// `spectral_bound` against known norms: a diagonal matrix, a rank-one matrix, and zeros.
    #[test]
    #[cfg_attr(miri, ignore = "minutes of arithmetic: tests/miri.rs reaches its one unsafe call (dot64)")]
    fn the_spectral_bound_holds_on_known_norms() {
        let d = 40;
        let mut diag = vec![0f64; d * d];
        (0..d).for_each(|i| diag[i * d + i] = 1e-6 * (1.0 + i as f64 / 10.0));
        let b = spectral_bound(&diag, d, d).unwrap();
        let want = 1e-6 * (1.0 + 39.0 / 10.0);
        assert!(b >= want && b <= want * 1.05, "{b} against {want}");
        // u v' with |u| = |v| = 1 scaled by 3e-7: norm 3e-7, Frobenius the same
        let (rows, cols) = (30, 70);
        let u: Vec<f64> = (0..rows).map(|i| (i * 7 % 11) as f64 - 5.0).collect();
        let v: Vec<f64> = (0..cols).map(|j| (j * 5 % 13) as f64 - 6.0).collect();
        let (nu, nv) = (u.iter().map(|x| x * x).sum::<f64>().sqrt(), v.iter().map(|x| x * x).sum::<f64>().sqrt());
        let m: Vec<f64> = (0..rows * cols).map(|x| 3e-7 * u[x / cols] / nu * v[x % cols] / nv).collect();
        let b = spectral_bound(&m, rows, cols).unwrap();
        assert!(b >= 3e-7 && b <= 3e-7 * 1.05, "{b}");
        let b = spectral_bound(&m.iter().copied().collect::<Vec<_>>(), cols, rows).unwrap(); // the same numbers read as 70 x 30
        assert!(b.is_finite());
        assert_eq!(spectral_bound(&vec![0f64; 12], 3, 4), Some(0.0));
    }

    /// `half_of` rounds as the machine's own conversion does (to nearest, ties to even), and
    /// `from_half` undoes it for every finite f16.
    #[test]
    #[cfg_attr(miri, ignore = "safe code, and long: nothing for Miri to check")]
    fn halves_round_to_nearest_even() {
        for h in (0..=u16::MAX).filter(|h| (h >> 10) & 0x1f != 0x1f) {
            assert_eq!(half_of(from_half(h)), h, "{h:#06x}");
        }
        let mut next = rng(0x9e37_79b9_7f4a_7c15);
        let mut xs: Vec<f32> = (0..200_000).map(|_| f32::from_bits(next() as u32 & 0x7fff_ffff)).filter(|x| *x < 65_504.0).collect();
        xs.extend((0..200_000).map(|_| (unit(&mut next) * 2.0 - 1.0) * 2f32.powi((next() % 40) as i32 - 30)));
        // every midpoint between two neighbouring f16s, and a step either side of it
        for h in 0u16..0x7bff {
            let mid = ((from_half(h) as f64 + from_half(h + 1) as f64) / 2.0) as f32;
            xs.extend([mid, mid.next_up(), mid.next_down()]);
        }
        for &x in &xs {
            let h = half_of(x);
            // the nearest f16 (in size: its neighbours' are no nearer), the even one on a tie
            let (size, got) = ((x as f64).abs(), from_half(h & 0x7fff) as f64);
            for other in [from_half((h & 0x7fff).saturating_sub(1)) as f64, from_half((h & 0x7fff) + 1) as f64] {
                assert!((size - got).abs() < (size - other).abs() || ((size - got).abs() == (size - other).abs() && h & 1 == 0), "{x} as {got}");
            }
            assert_eq!(h & 0x8000 != 0, x.is_sign_negative(), "{x}");
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("f16c") {
                // SAFETY: the machine has F16C (checked).
                let machine = unsafe { f16c(x) };
                assert_eq!(h, machine, "{x}");
            }
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "f16c")]
        unsafe fn f16c(x: f32) -> u16 {
            use std::arch::x86_64::*;
            _mm_extract_epi16::<0>(_mm_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm_set1_ps(x))) as u16
        }
    }

    /// Rows for `kept_rows_answer_as_the_lists_did`: `n` rows of `d` dimensions in 40 clusters.
    fn cluster_rows(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut next = rng(seed);
        let mut unit = move || (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
        let fall = |j: usize| 1.0 / (1.0 + j as f32 * 0.05);
        let clusters = 40;
        let centres: Vec<f32> = (0..clusters * d).map(|i| unit() * fall(i % d)).collect();
        (0..n * d).map(|i| centres[(i / d * 7919) % clusters * d + i % d] + 0.3 * unit() * fall(i % d)).collect()
    }

    /// Under a sparse filter, the search that reads the kept rows (`scan_kept`) against the search
    /// through the lists before it (`NO_KEPT`) and brute force, on small segments of one to four
    /// levels (8 and 4 bits, records and sections, CRCs and sums, L2 and cosine): filters that keep
    /// one row in 9, 20 and 300, one row, none, and one row short of one in 8; k of 1 to more
    /// than the rows kept; every list and some, proving and not; with rows added since, kept by
    /// bits or all of them. Every bound holds, only kept rows come back, each once, nearest lower
    /// bound first; a search that proves scores to the true top k, says where it may stop, and
    /// returns the rows with bounds (and their bounds) that the lists did.
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn kept_rows_answer_as_the_lists_did() {
        use crate::{Added, BuildOptions, Hit, Tail, Tolerance};
        let (n, d, added) = (2600, 160, 260);
        let configs: Vec<(&str, BuildOptions)> = vec![
            ("four levels", BuildOptions { lists: 40, rest: 0.0, levels: vec![32, 32, 32, 64], ..Default::default() }),
            ("one level", BuildOptions { lists: 30, rest: 0.0, levels: vec![160], ..Default::default() }),
            ("two levels, crc", BuildOptions { lists: 50, rest: 0.0, levels: vec![64, 96], check_sums: false, ..Default::default() }),
            ("4-bit tail, cosine", BuildOptions { lists: 40, rest: 0.0, levels: vec![32, 64, 64], bits: vec![8, 8, 4], metric: Metric::Cosine, ..Default::default() }),
            ("sections, no checks", BuildOptions { lists: 40, rest: 0.0, records: false, checks: false, sketch: Some(0), ..Default::default() }),
            ("default", BuildOptions { lists: 40, ..Default::default() }),
            ("coarse 4-bit tail", BuildOptions { lists: 40, rest: 0.0, levels: vec![32, 128], bits: vec![8, 4], clip: 1.5, ..Default::default() }),
        ];
        let mut bad: Vec<String> = Vec::new();
        let (mut searches, mut kept_path_used) = (0usize, 0usize);
        let (mut found_new, mut found_old, mut asked) = (0usize, 0usize, 0usize); // (true neighbours among the rows a search that need not prove returns)
        let (mut closed_new, mut closed_old) = (0usize, 0usize); // (and such searches that end with a closing row)
        // (searches of some lists that read every kept row instead, `reads_every_kept`; and of
        // those that need not prove, the true neighbours returned, by them and through the lists)
        let (mut every_kept, mut every_asked, mut every_new, mut every_old) = (0usize, 0usize, 0usize, 0usize);
        for (ci, (name, o)) in configs.iter().enumerate() {
            // (built from the first n rows; the rest are added)
            let rows = cluster_rows(n + added, d, 0x9e37_79b9 + ci as u64);
            let bytes = crate::build(&rows[..n * d], d, &(0..n as u64).collect::<Vec<_>>(), o).unwrap();
            let mut words = vec![0u64; bytes.len().div_ceil(8)];
            // SAFETY: the words hold at least bytes.len() bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
            // SAFETY: the words' bytes, 8-aligned.
            let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
            let metric = seg.metric;
            let lists = seg.lists();
            let encoded: Vec<Encoded> = rows[n * d..].chunks_exact(d).map(|v| seg.encode(v).unwrap()).collect();
            let extra = Extra::new(&seg, added, |i| {
                let e = &encoded[i];
                Added { id: (n + i) as u64, list: e.list, norm: e.norm, codes: &e.codes, numbers: &e.numbers, sketch: &e.sketch, sketch_numbers: e.sketch_numbers }
            });
            let dist = |q: &[f32], id: u64| -> f64 {
                let r = &rows[id as usize * d..][..d];
                let norm = |v: &[f32]| if metric == Metric::Cosine { v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt() } else { 1.0 };
                let (nq, nr) = (norm(q), norm(r));
                q.iter().zip(r).map(|(&a, &b)| (a as f64 / nq - b as f64 / nr).powi(2)).sum()
            };
            let hash = |id: u64| id.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 20;
            let filters: Vec<(String, Box<dyn Fn(u64) -> bool>)> = vec![
                ("1 in 9".into(), Box::new(move |id| hash(id) % 9 == 0)),
                ("1 in 20".into(), Box::new(move |id| hash(id) % 20 == 0)),
                ("1 in 300".into(), Box::new(move |id| hash(id) % 300 == 0)),
                ("one row".into(), Box::new(move |id| id == 1234)),
                ("none".into(), Box::new(|_| false)),
                ("one short of 1 in 8".into(), Box::new(move |id| id < (n as u64).div_ceil(8) - 1)),
            ];
            for (fname, keeps) in &filters {
                let mut bits = vec![0u64; n.div_ceil(64)];
                seg.ids.iter().enumerate().filter(|(_, &id)| keeps(id)).for_each(|(p, _)| bits[p / 64] |= 1 << (p % 64));
                assert!(bits.iter().map(|w| w.count_ones() as usize).sum::<usize>() * 8 < n, "{fname}: sparse");
                let list: Vec<u32> = seg.ids.iter().enumerate().filter(|(_, &id)| keeps(id)).map(|(p, _)| p as u32).collect();
                let mut extra_bits = vec![0u64; added.div_ceil(64)];
                (0..added).filter(|&i| keeps((n + i) as u64)).for_each(|i| extra_bits[extra.order()[i] as usize / 64] |= 1 << (extra.order()[i] % 64));
                for (aname, also) in [("none added", &[][..]), ("added, all kept", &[(&extra, None)][..]), ("added, filtered", &[(&extra, Some(&extra_bits[..]))][..])] {
                    let kept = |id: u64| if (id as usize) < n { keeps(id) } else { !also.is_empty() && (also[0].1.is_none() || keeps(id)) };
                    let kept_count = (0..(n + added) as u64).filter(|&id| kept(id)).count();
                    // (rows at random, and rows the filter keeps)
                    let mut queries: Vec<usize> = (0..3).map(|qi| (qi * 977 + 13) % (n + added)).collect();
                    queries.extend((0..n + added).filter(|&id| kept(id as u64)).step_by(7).take(3));
                    for (qi, &qr) in queries.iter().enumerate() {
                        let q = &rows[qr * d..][..d];
                        let mut truth: Vec<(f64, u64)> = (0..(n + added) as u64).filter(|&id| kept(id)).map(|id| (dist(q, id), id)).collect();
                        truth.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        for k in [1, 3, 10, 40, kept_count + 3] {
                            for (probes, tail) in [(0, 1.0), (0, 0.5), (lists / 4, 1.0), (lists / 4, 0.5), (1, 1.0), (2, 0.5)] {
                                let how = format!("{name}, {fname}, {aname}, query {qi}, k {k}, {probes} lists, share {tail}");
                                let mut sc = Scratch::default();
                                let new = seg.search_also(q, k, probes, Tolerance::default(), Some(&bits), Tail::from(tail), also, &mut sc);
                                let all_kept = sc.read_every_kept();
                                every_kept += all_kept as usize;
                                // (and the same filter given as a list of rows)
                                let mut sl = Scratch::default();
                                let listed = seg.search_rows(q, k, probes, Tolerance::default(), &list, Tail::from(tail), also, &mut sl);
                                if listed != new || (sl.swept, sl.outlasted, sl.finished, sl.read_every_kept()) != (sc.swept, sc.outlasted, sc.finished, all_kept) {
                                    bad.push(format!("{how}: the filter's rows as a list: {listed:?}, as bits {new:?}"));
                                }
                                if all_kept && (probes == 0 || probes >= lists) {
                                    bad.push(format!("{how}: a search of every list took the rule for some"));
                                }
                                // (a search under a filter names no lists: the host takes it to depend on all)
                                if sc.lists_used().is_some() {
                                    bad.push(format!("{how}: names the lists it used"));
                                }
                                NO_KEPT.with(|c| c.set(true));
                                let mut sc2 = Scratch::default();
                                let old = seg.search_also(q, k, probes, Tolerance::default(), Some(&bits), Tail::from(tail), also, &mut sc2);
                                NO_KEPT.with(|c| c.set(false));
                                searches += 1;
                                kept_path_used += (new != old) as usize;
                                if sc.damage().is_some() {
                                    bad.push(format!("{how}: damage {:?}", sc.damage()));
                                    continue;
                                }
                                let proves = tail == 1.0 || probes == 0;
                                if !proves {
                                    let top = &truth[..k.min(truth.len())];
                                    asked += top.len();
                                    found_new += top.iter().filter(|t| new.iter().any(|h| h.id == t.1)).count();
                                    found_old += top.iter().filter(|t| old.iter().any(|h| h.id == t.1)).count();
                                    closed_new += new.iter().any(|h| !h.upper.is_finite()) as usize;
                                    closed_old += old.iter().any(|h| !h.upper.is_finite()) as usize;
                                    if all_kept {
                                        every_asked += top.len();
                                        every_new += top.iter().filter(|t| new.iter().any(|h| h.id == t.1)).count();
                                        every_old += top.iter().filter(|t| old.iter().any(|h| h.id == t.1)).count();
                                    }
                                }
                                // the contract, of the new search
                                let mut ids: Vec<u64> = new.iter().map(|h| h.id).collect();
                                ids.sort_unstable();
                                ids.dedup();
                                if ids.len() != new.len() {
                                    bad.push(format!("{how}: an id twice: {new:?}"));
                                }
                                if !new.windows(2).all(|w| w[0].lower <= w[1].lower) {
                                    bad.push(format!("{how}: not nearest lower bound first"));
                                }
                                for h in &new {
                                    let t = dist(q, h.id);
                                    if !kept(h.id) {
                                        bad.push(format!("{how}: row {} not kept", h.id));
                                    }
                                    if !(h.lower <= t && t <= h.upper) {
                                        bad.push(format!("{how}: row {} bounds {}..{} miss {t}", h.id, h.lower, h.upper));
                                    }
                                }
                                // (a search that proves and reads every kept row: as one of every list)
                                if probes == 0 || (all_kept && proves) {
                                    let mut scored: Vec<(f64, u64)> = new.iter().map(|h| (dist(q, h.id), h.id)).collect();
                                    scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
                                    scored.truncate(k);
                                    if scored[..] != truth[..k.min(truth.len())] {
                                        bad.push(format!("{how}: not the top k"));
                                    }
                                    if !(new.len() >= truth.len() || new.iter().any(|h| h.lower >= truth[k.min(truth.len()) - 1].0)) {
                                        bad.push(format!("{how}: nothing tells the host it may stop"));
                                    }
                                }
                                if proves {
                                    // the rows with bounds, and their bounds, as the lists gave them
                                    let core = |hits: &[Hit]| {
                                        let mut c: Vec<(u64, u64, u64)> = hits.iter().filter(|h| h.upper.is_finite()).map(|h| (h.id, h.lower.to_bits(), h.upper.to_bits())).collect();
                                        c.sort_unstable();
                                        c
                                    };
                                    let closing = |hits: &[Hit]| hits.iter().filter(|h| !h.upper.is_finite()).map(|h| h.lower).collect::<Vec<_>>();
                                    // (one of some lists that read every kept row: as the search of every list)
                                    let old = if all_kept {
                                        let mut sc3 = Scratch::default();
                                        seg.search_also(q, k, 0, Tolerance::default(), Some(&bits), Tail::from(tail), also, &mut sc3)
                                    } else {
                                        old
                                    };
                                    if core(&new) != core(&old) {
                                        bad.push(format!("{how}: rows with bounds differ:\n  new {new:?}\n  old {old:?}"));
                                    } else if closing(&new).len() != closing(&old).len() || closing(&new).iter().zip(closing(&old)).any(|(a, b)| a.to_bits() != b.to_bits()) {
                                        bad.push(format!("{how}: closing rows differ:\n  new {new:?}\n  old {old:?}"));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        eprintln!("{searches} searches, {kept_path_used} with answers that differ from the lists' in some way; {} faults; searches that need not prove returned {found_new} of {asked} true neighbours, through the lists {found_old}; {closed_new} of them closed with a row ruled out, through the lists {closed_old}; {every_kept} searches of some lists read every kept row, and of those that need not prove found {every_new} of {every_asked} true neighbours, through the lists {every_old}", bad.len());
        for b in bad.iter().take(30) {
            eprintln!("{b}");
        }
        assert!(bad.is_empty(), "{} faults, first: {}", bad.len(), bad[0]);
        assert!(every_kept > 0 && every_asked > 0, "the rule chose every kept row somewhere");
        assert!(every_new >= every_old, "reading every kept row found fewer true neighbours than the lists did");
    }

    /// The rule that sends a search of some lists under a sparse filter to every kept row, on
    /// Cohere 1M's shape (1M rows in 15,627 lists): the lists at one row in 10 and one in 100 (where
    /// they were less work, measured), every kept row at one in 1,000 and one in 10,000, and where
    /// the lists hold every kept row anyway.
    /// Under a filter that keeps most rows (a host's rows deleted since the build, say), a search of
    /// some lists names the lists it read (`Scratch::lists_used`), and rows added to any other list,
    /// no farther from the mean than the segment's rows, change none of its answers. And rows
    /// encoded for another segment are refused, not read past their end (`Extra::levels`).
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn a_dense_filter_names_its_lists() {
        use crate::{Added, BuildOptions, Tail, Tolerance};
        let segment = |n: usize, d: usize, seed: u64| -> (Vec<f32>, Vec<u64>) {
            let rows = cluster_rows(n, d, seed);
            let bytes = crate::build(&rows[..(n - 400) * d], d, &(0..(n - 400) as u64).collect::<Vec<_>>(), &BuildOptions { lists: 60, ..Default::default() }).unwrap();
            let mut words = vec![0u64; bytes.len().div_ceil(8)];
            // SAFETY: the words hold at least bytes.len() bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
            (rows, words)
        };
        // SAFETY (both): the words' bytes, 8-aligned.
        let view = |w: &[u64]| unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), w.len() * 8) };
        let (n, d) = (3000, 96);
        let (rows, words) = segment(n + 400, d, 0x5eed);
        let seg = Segment::from_bytes(view(&words)).unwrap();
        let lists = seg.lists();
        // (7 rows in 8 kept, at random)
        let hash = |p: usize| (p as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 20;
        let mut bits = vec![0u64; n.div_ceil(64)];
        (0..n).filter(|&p| hash(p) % 8 != 0).for_each(|p| bits[p / 64] |= 1 << (p % 64));
        let encoded: Vec<Encoded> = rows[n * d..].chunks_exact(d).map(|v| seg.encode(v).unwrap()).collect();
        let added = |e: &[usize]| {
            Extra::new(&seg, e.len(), |j| {
                let x = &encoded[e[j]];
                Added { id: (n + e[j]) as u64, list: x.list, norm: x.norm, codes: &x.codes, numbers: &x.numbers, sketch: &x.sketch, sketch_numbers: x.sketch_numbers }
            })
        };
        let (mut named, mut with_others) = (0, 0);
        for qi in 0..20 {
            let q = &rows[((qi * 131 + 7) % n) * d..][..d];
            for (probes, tail) in [(lists / 6, 1.0), (lists / 6, 0.5), (3, 1.0), (lists / 2, 0.5)] {
                let how = format!("query {qi}, {probes} lists, share {tail}");
                let mut sc = Scratch::default();
                let hits = seg.search_also(q, 10, probes, Tolerance::default(), Some(&bits), Tail::from(tail), &[], &mut sc);
                let used = sc.lists_used().unwrap_or_else(|| panic!("{how}: names no lists")).to_vec();
                assert!(used.len() < lists, "{how}");
                named += 1;
                let others: Vec<usize> = (0..encoded.len()).filter(|&i| !used.contains(&encoded[i].list) && encoded[i].norm as f64 <= seg.bmax).collect();
                if others.is_empty() {
                    continue;
                }
                with_others += 1;
                let extra = added(&others);
                let mut sc2 = Scratch::default();
                let again = seg.search_also(q, 10, probes, Tolerance::default(), Some(&bits), Tail::from(tail), &[(&extra, None)], &mut sc2);
                assert_eq!(hits, again, "{how}: rows added to {} lists it did not name", others.len());
            }
        }
        assert!(named == 80 && with_others > 40, "{named} {with_others}");
        // Rows encoded for a segment of another dimension, with as many lists.
        let (rows_b, words_b) = segment(n + 400, 64, 0xbeef);
        let other = Segment::from_bytes(view(&words_b)).unwrap();
        assert_eq!(other.lists(), lists);
        let enc_b: Vec<Encoded> = rows_b[n * 64..][..5 * 64].chunks_exact(64).map(|v| other.encode(v).unwrap()).collect();
        let foreign = Extra::new(&other, 5, |j| {
            let x = &enc_b[j];
            Added { id: (n + j) as u64, list: x.list, norm: x.norm, codes: &x.codes, numbers: &x.numbers, sketch: &x.sketch, sketch_numbers: x.sketch_numbers }
        });
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| seg.search_also(&rows[..d], 10, 0, Tolerance::default(), None, Tail::from(1.0), &[(&foreign, None)], &mut Scratch::default())));
        assert!(refused.is_err(), "rows encoded for another segment are refused");
    }

    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn every_kept_row_where_that_is_less_work() {
        let (rows, lists) = (1_000_000, 15_627);
        for probes in [1024, 2048, 4096] {
            let read = probes as f64 / lists as f64;
            for (every, kept, all) in [(10, 100_000, false), (100, 10_000, false), (1000, 1_000, true), (10_000, 100, true), (0, 0, true)] {
                assert_eq!(reads_every_kept(kept, read, probes, rows, lists), all, "one row in {every}, {probes} lists");
            }
        }
        assert!(reads_every_kept(10_000, 1.0, 15_000, rows, lists), "every list with rows");
        assert!(reads_every_kept(1_000, 0.001, 16, rows, lists), "few lists, few rows kept");
        assert!(!reads_every_kept(2_000, 0.1, 10, 100_000, 1_563), "few lists to rank");
    }

    /// The row that closes a search under a sparse filter is one it ruled out, never one it also
    /// returns with bounds. Here the first level bounds a row near the query more tightly than all
    /// its levels do (coarse codes past it, and rows that differ from the query only in the first
    /// level's coordinates, so that its bound on the rest is exact), so a row read on and found
    /// while the bar was low can be ruled out by its first level alone once a nearer row sets the
    /// bar: the query is row x, added again after the build, and the filter keeps it and one of
    /// the rows x + t e (e a row of the basis that the first level codes, t on a geometric grid),
    /// which is read on first (the segment's rows go before the added ones). The search through
    /// the lists (`NO_KEPT`) never returned a row twice; nor does the one that reads the kept rows.
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn the_closing_row_is_not_a_row_returned_with_bounds() {
        use crate::{Added, BuildOptions, Tail, Tolerance};
        let (d, base, grid) = (160, 6000, 1200);
        let t_of = |i: usize| 0.1 * 1.004f32.powi(i as i32);
        let rows = cluster_rows(base, d, 0x51ed_27a3);
        let x = rows[5 * d..6 * d].to_vec();
        let (mut twice, mut within) = (Vec::new(), 0);
        for o in [
            BuildOptions { lists: 30, rest: 0.0, levels: vec![32, 64, 64], bits: vec![8, 4, 4], ..Default::default() },
            BuildOptions { lists: 30, rest: 0.0, levels: vec![32, 128], bits: vec![8, 4], clip: 1.5, ..Default::default() },
            BuildOptions { lists: 30, rest: 0.0, levels: vec![16, 144], clip: 1.0, ..Default::default() },
        ] {
            let build = |rows: &[f32]| -> Vec<u64> {
                let n = rows.len() / d;
                let bytes = crate::build(rows, d, &(0..n as u64).collect::<Vec<_>>(), &o).unwrap();
                let mut words = vec![0u64; bytes.len().div_ceil(8)];
                // SAFETY: the words hold at least bytes.len() bytes.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
                words
            };
            // SAFETY (both): the words' bytes, 8-aligned.
            let view = |w: &[u64]| unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), w.len() * 8) };
            // (the directions the first level codes: of the rows without the grid, which moves them little)
            let first = build(&rows);
            let seg = Segment::from_bytes(view(&first)).unwrap();
            let lead: Vec<Vec<f32>> = (0..seg.levels[0].hi).map(|j| seg.basis[j * d..][..d].to_vec()).collect();
            let mut all = rows.clone();
            for i in 0..grid {
                all.extend(x.iter().zip(&lead[i % lead.len()]).map(|(a, e)| a + t_of(i) * e));
            }
            let n = base + grid;
            let words = build(&all);
            let seg = Segment::from_bytes(view(&words)).unwrap();
            let e = seg.encode(&x).unwrap();
            let extra = Extra::new(&seg, 1, |_| Added { id: n as u64, list: e.list, norm: e.norm, codes: &e.codes, numbers: &e.numbers, sketch: &e.sketch, sketch_numbers: e.sketch_numbers });
            let one = [1u64];
            for g in base..n {
                let p = seg.ids.iter().position(|&id| id == g as u64).unwrap();
                let mut bits = vec![0u64; n.div_ceil(64)];
                bits[p / 64] |= 1 << (p % 64);
                for lists in [false, true] {
                    NO_KEPT.with(|c| c.set(lists));
                    let mut sc = Scratch::default();
                    let hits = seg.search_also(&x, 1, 0, Tolerance::default(), Some(&bits), Tail::from(1.0), &[(&extra, Some(&one[..]))], &mut sc);
                    NO_KEPT.with(|c| c.set(false));
                    within += hits.iter().filter(|h| h.id == g as u64 && h.upper.is_finite()).count();
                    if hits.iter().filter(|h| h.id == g as u64).count() > 1 {
                        twice.push(format!("{}levels {:?} bits {:?}, row x + t e at t = {:e}: {hits:?}", if lists { "through the lists, " } else { "" }, o.levels, o.bits, t_of(g - base)));
                    }
                }
            }
        }
        assert!(within > 0, "no row of the grid comes back with bounds");
        assert!(twice.is_empty(), "{} searches return a row twice, first: {}", twice.len(), twice[0]);
    }

    /// Near a group of near-copies, a search of some lists, proving or not, still closes its
    /// result, with a row ruled out with proof (not one it returns) whose bound is at most its
    /// true distance.
    /// Without one the host cannot release the rows it holds and searches again, wider, until a
    /// search reads every list: approximate searches near such groups were slower than the exact
    /// search (138,000 rows of Cohere 1M with 2,000 groups of 20 near-copies).
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn a_search_near_copies_closes() {
        use crate::{BuildOptions, Tolerance};
        let (d, base, groups, copies, k) = (160, 6000, 30, 19, 10);
        let mut rows = cluster_rows(base, d, 0x6e64_7570);
        let mut next = rng(0x6e64_7571);
        // (about a standard normal: four uniforms on -1..1, scaled)
        let mut gauss = move || (0..4).map(|_| (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).sum::<f32>() * 0.866;
        let picked: Vec<usize> = (0..groups).map(|g| g * (base / groups) + 7).collect();
        for &p in &picked {
            let row = rows[p * d..][..d].to_vec();
            let scale = 0.01 * row.iter().map(|x| x * x).sum::<f32>().sqrt() / (d as f32).sqrt();
            for _ in 0..copies {
                for &x in &row {
                    let noise = scale * gauss();
                    rows.push(x + noise);
                }
            }
        }
        let n = rows.len() / d;
        let bytes = crate::build(&rows, d, &(0..n as u64).collect::<Vec<_>>(), &BuildOptions { lists: 40, ..Default::default() }).unwrap();
        let mut words = vec![0u64; bytes.len().div_ceil(8)];
        // SAFETY: the words hold at least bytes.len() bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
        // SAFETY: the words' bytes, 8-aligned.
        let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
        let dist = |q: &[f32], id: u64| -> f64 { q.iter().zip(&rows[id as usize * d..][..d]).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum() };
        let (mut searches, mut closed, mut bad) = (0, 0, Vec::<String>::new());
        for &p in &picked {
            let row = &rows[p * d..][..d];
            let scale = 0.05 * row.iter().map(|x| x * x).sum::<f32>().sqrt() / (d as f32).sqrt();
            let q: Vec<f32> = row.iter().map(|&x| x + scale * gauss()).collect();
            for (probes, tail) in [1, 2, 4, 8].into_iter().flat_map(|p| [(p, 0.5), (p, 1.0)]) {
                let mut sc = Scratch::default();
                let hits = seg.search_also(&q, k, probes, Tolerance::default(), None, tail, &[], &mut sc);
                searches += 1;
                let closing: Vec<&Hit> = hits.iter().filter(|h| !h.upper.is_finite()).collect();
                closed += (closing.len() == 1) as usize;
                for h in &hits {
                    let t = dist(&q, h.id);
                    if h.lower > t || (h.upper.is_finite() && t > h.upper) {
                        bad.push(format!("group of row {p}, {probes} lists, tail {tail}: row {} bounds {}..{} miss {t}", h.id, h.lower, h.upper));
                    }
                }
                if closing.len() > 1 || closing.iter().any(|c| hits.iter().filter(|h| h.id == c.id).count() > 1) {
                    bad.push(format!("group of row {p}, {probes} lists, tail {tail}: closing rows {closing:?}"));
                }
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
        assert_eq!(closed, searches, "{} of {searches} searches near a group return no row to close with", searches - closed);
    }

    /// `bytes` in 8-aligned words (the last padded with zeros).
    fn words_of(bytes: &[u8]) -> Vec<u64> {
        let mut words = vec![0u64; bytes.len().div_ceil(8)];
        // SAFETY: the words hold at least bytes.len() bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
        words
    }

    /// The first `len` bytes of `words`.
    fn bytes_in(words: &[u64], len: usize) -> &[u8] {
        assert!(len <= 8 * words.len());
        // SAFETY: within the words.
        unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), len) }
    }

    fn bytes_in_mut(words: &mut [u64], len: usize) -> &mut [u8] {
        assert!(len <= 8 * words.len());
        // SAFETY: within the words.
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), len) }
    }

    /// A segment of the first `n` of `rows` (d dimensions, ids 0..n) built with `o`, as words.
    fn built_words(rows: &[f32], n: usize, d: usize, o: &crate::BuildOptions) -> Vec<u64> {
        words_of(&crate::build(&rows[..n * d], d, &(0..n as u64).collect::<Vec<_>>(), o).unwrap())
    }

    /// `rows` (d dimensions) encoded for `seg` and added, with ids from `first` on.
    fn added_rows(seg: &Segment, rows: &[f32], d: usize, first: usize) -> Extra {
        let encoded: Vec<Encoded> = rows.chunks_exact(d).map(|v| seg.encode(v).unwrap()).collect();
        Extra::new(seg, encoded.len(), |i| {
            let e = &encoded[i];
            crate::Added { id: (first + i) as u64, list: e.list, norm: e.norm, codes: &e.codes, numbers: &e.numbers, sketch: &e.sketch, sketch_numbers: e.sketch_numbers }
        })
    }

    /// Where an `Extra`'s sections start in its bytes and how long each is (before padding), for
    /// `rows` rows of `seg`.
    fn extra_layout(seg: &Segment, rows: usize) -> (Vec<usize>, Vec<usize>) {
        let shape = Shape::of(seg);
        let sizes = extra_sections(rows, seg.lists(), &shape).unwrap();
        let starts = sizes.iter().scan(shape.head(), |at, &s| Some(std::mem::replace(at, *at + s.next_multiple_of(8)))).collect();
        (starts, sizes)
    }

    /// Writes the checksums of an `Extra`'s bytes again (those of its sections read whole and the
    /// one at the end), after a test changed them, where they lie for `rows` rows of `seg`.
    fn reseal_extra(seg: &Segment, rows: usize, bytes: &mut [u8]) {
        let (starts, sizes) = extra_layout(seg, rows);
        let (nl, head) = (seg.levels.len(), Shape::of(seg).head());
        let slots_at = starts[7 + 2 * nl];
        let crc = |b: &[u8], from: usize, len: usize| check::crc(&[&b[from..from + len]]) as u64;
        let slots = [crc(bytes, 0, head), crc(bytes, starts[0], sizes[0]), crc(bytes, starts[1], sizes[1]), crc(bytes, starts[2], sizes[2]), crc(bytes, starts[3], sizes[3]), crc(bytes, starts[4 + 2 * nl], sizes[4 + 2 * nl]), crc(bytes, starts[5 + 2 * nl], sizes[5 + 2 * nl])];
        for (i, v) in slots.iter().enumerate() {
            bytes[slots_at + 8 * i..][..8].copy_from_slice(&v.to_le_bytes());
        }
        let len = bytes.len();
        let crc = check::crc(&[&bytes[..len - 8]]) as u64;
        bytes[len - 8..].copy_from_slice(&crc.to_le_bytes());
    }

    /// `extra`'s bytes, checking that both ways of writing them give the same, `byte_len` of them.
    fn extra_bytes(extra: &Extra) -> Vec<u8> {
        let bytes = extra.to_bytes();
        let mut streamed = Vec::new();
        extra.write_to(&mut streamed).unwrap();
        assert!(bytes.len() == extra.byte_len() && streamed == bytes, "write_to and to_bytes");
        bytes
    }

    /// `owned` and `borrowed`, the same rows, answer every search alike: k of 1, 10 and 100, of
    /// some lists (proving and not) and of every list, with and without bits for the added rows
    /// (and once with a sparse filter on the segment's rows too), and within radii.
    fn answer_alike(seg: &Segment, rows: &[f32], d: usize, n: usize, owned: &Extra, borrowed: &Extra, what: &str) {
        assert!(owned.rows() == borrowed.rows() && owned.order() == borrowed.order() && owned.ids() == borrowed.ids(), "{what}");
        assert!((0..owned.rows()).all(|p| owned.given(p) == borrowed.given(p)), "{what}");
        let added = owned.rows();
        let mut bits = vec![0u64; added.div_ceil(64)];
        (0..added).filter(|p| p % 3 != 1).for_each(|p| bits[p / 64] |= 1 << (p % 64));
        let mut sparse = vec![0u64; n.div_ceil(64)];
        (0..n).step_by(13).for_each(|p| sparse[p / 64] |= 1 << (p % 64));
        let lists = seg.lists();
        let mut queries: Vec<Vec<f32>> = (0..3).map(|i| rows[(n + i * 37 % added.max(1)) * d..][..d].to_vec()).collect();
        queries.extend((0..2).map(|i| rows[(i * 911 + 5) % n * d..][..d].to_vec()));
        queries.push(rows[..d].iter().zip(&rows[d..2 * d]).map(|(a, b)| 0.5 * (a + b) + 0.1).collect());
        let mut added_hits = 0;
        for (qi, q) in queries.iter().enumerate() {
            for k in [1, 10, 100] {
                for (probes, tail) in [((lists / 4).max(1), 1.0), ((lists / 4).max(1), 0.5), (0, 1.0)] {
                    for (include, mask) in [(None, None), (None, Some(&bits[..])), (Some(&sparse[..]), Some(&bits[..]))] {
                        let how = format!("{what}: query {qi}, k {k}, {probes} lists, tail {tail}, filter {}, bits {}", include.is_some(), mask.is_some());
                        let a = seg.search_also(q, k, probes, Tolerance::default(), include, Tail::from(tail), &[(owned, mask)], &mut Scratch::default());
                        let b = seg.search_also(q, k, probes, Tolerance::default(), include, Tail::from(tail), &[(borrowed, mask)], &mut Scratch::default());
                        assert_eq!(a, b, "{how}");
                        added_hits += a.iter().filter(|h| h.id as usize >= n).count();
                    }
                }
            }
            let near = seg.search_also(q, 10, 0, Tolerance::default(), None, 1.0, &[(owned, None)], &mut Scratch::default());
            for radius2 in [near[0].lower, near[near.len() / 2].lower, near[near.len() - 1].lower] {
                for mask in [None, Some(&bits[..])] {
                    let a = seg.within_also(q, radius2, Tolerance::default(), None, &[(owned, mask)], &mut Scratch::default());
                    let b = seg.within_also(q, radius2, Tolerance::default(), None, &[(borrowed, mask)], &mut Scratch::default());
                    assert_eq!(a, b, "{what}: query {qi} within {radius2}, bits {}", mask.is_some());
                }
            }
        }
        assert!(added == 0 || added_hits > 0, "{what}: no added row came back");
    }

    /// Segments to add rows to: with and without sketches, records and read checks, levels of 8
    /// bits and a level of 4, L2 and cosine.
    fn extra_configs() -> Vec<(&'static str, crate::BuildOptions)> {
        use crate::BuildOptions;
        vec![
            ("default", BuildOptions { lists: 30, ..Default::default() }),
            ("no sketches, sections, no checks", BuildOptions { lists: 30, sketch: Some(0), records: false, checks: false, ..Default::default() }),
            ("4-bit level, cosine", BuildOptions { lists: 40, rest: 0.0, levels: vec![32, 32, 32], bits: vec![8, 8, 4], metric: Metric::Cosine, ..Default::default() }),
            ("4-bit tail, no sketches", BuildOptions { lists: 25, rest: 0.0, levels: vec![32, 64], bits: vec![8, 4], sketch: Some(0), check_sums: false, ..Default::default() }),
        ]
    }

    /// An `Extra` written as bytes and read back borrowing them answers every search as the one
    /// it was written from, and holds the same rows in the same order; with and without the
    /// checksum read; and one of no rows does the same as none at all.
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn extra_bytes_round_trip() {
        let (n, added, d) = (2600, 300, 96);
        let (mut sketched, mut four) = (false, false);
        for (ci, (name, o)) in extra_configs().iter().enumerate() {
            let rows = cluster_rows(n + added, d, 0x51ed_270b + ci as u64);
            let words = built_words(&rows, n, d, o);
            let seg = Segment::from_bytes(bytes_in(&words, words.len() * 8)).unwrap();
            sketched |= seg.sketch_bytes() > 0;
            four |= seg.levels.iter().any(|l| l.bits == 4);
            let owned = added_rows(&seg, &rows[n * d..], d, n);
            let bytes = extra_bytes(&owned);
            let held = words_of(&bytes);
            for check_sum in [true, false] {
                // SAFETY: `held` outlives the Extra and is not changed.
                let borrowed = unsafe { Extra::from_bytes(&seg, bytes_in(&held, bytes.len()), check_sum) }.unwrap();
                let within = |p: *const u8| (p as usize).wrapping_sub(held.as_ptr() as usize) < bytes.len();
                let units = borrowed.checks.as_ref().unwrap().units;
                let mut views = vec![within(borrowed.off.as_ptr().cast()), within(borrowed.ids.as_ptr().cast()), within(borrowed.order.as_ptr().cast()), within(borrowed.given.as_ptr().cast()), within(units.as_ptr().cast())];
                views.extend(borrowed.codes.iter().map(|c| within(c.as_ptr().cast())).chain(borrowed.meta.iter().map(|m| within(m.as_ptr().cast()))));
                views.extend([matches!(borrowed.sketch, Buf::Borrowed(_)), matches!(borrowed.sketch_numbers, Buf::Borrowed(_))]);
                assert!(views.iter().all(|&v| v), "{name}: every buffer borrowed from the bytes {views:?}");
                assert_eq!(extra_bytes(&borrowed), bytes, "{name}: written again");
                answer_alike(&seg, &rows, d, n, &owned, &borrowed, &format!("{name}, checksum {check_sum}"));
            }
            // No rows.
            let none = Extra::new(&seg, 0, |_| unreachable!());
            let bytes = extra_bytes(&none);
            assert_eq!(bytes.len(), seg_head_len(&seg) + 8 * (seg.lists() + 1) + 8 * EXTRA_SLOTS + 8, "{name}: no rows");
            let held = words_of(&bytes);
            // SAFETY: as above.
            let empty = unsafe { Extra::from_bytes(&seg, bytes_in(&held, bytes.len()), true) }.unwrap();
            assert!(empty.rows() == 0 && empty.order().is_empty() && empty.ids().is_empty(), "{name}");
            for q in rows.chunks_exact(d).step_by(701) {
                let alone = seg.search_also(q, 10, 0, Tolerance::default(), None, 1.0, &[], &mut Scratch::default());
                for e in [&none, &empty] {
                    assert_eq!(seg.search_also(q, 10, 0, Tolerance::default(), None, 1.0, &[(e, None)], &mut Scratch::default()), alone, "{name}: no rows");
                    assert_eq!(seg.search_also(q, 10, 3, Tolerance::default(), None, 0.5, &[(e, None)], &mut Scratch::default()), seg.search_with(q, 10, 3, Tolerance::default(), None, 0.5, &mut Scratch::default()), "{name}: no rows");
                }
            }
        }
        assert!(sketched && four, "segments with sketches and with a 4-bit level among them");
    }

    /// The header's bytes for `seg`'s shape.
    fn seg_head_len(seg: &Segment) -> usize {
        Shape::of(seg).head()
    }

    /// A fold of rows added since, borrowed from bytes, writes the segment it writes with them
    /// owned, byte for byte: all of them, and some of them beside some of the segment's rows and an
    /// empty batch.
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn extra_bytes_fold_as_owned() {
        let (n, added, d) = (2600, 300, 96);
        for (ci, (name, o)) in extra_configs().iter().enumerate() {
            let rows = cluster_rows(n + added, d, 0x7f4a_7c15 + ci as u64);
            let words = built_words(&rows, n, d, o);
            let seg = Segment::from_bytes(bytes_in(&words, words.len() * 8)).unwrap();
            let owned = added_rows(&seg, &rows[n * d..], d, n);
            let none = Extra::new(&seg, 0, |_| unreachable!());
            let (bytes, bytes_none) = (owned.to_bytes(), none.to_bytes());
            let (held, held_none) = (words_of(&bytes), words_of(&bytes_none));
            // SAFETY: the words outlive the Extras and are not changed.
            let (borrowed, borrowed_none) = unsafe { (Extra::from_bytes(&seg, bytes_in(&held, bytes.len()), true).unwrap(), Extra::from_bytes(&seg, bytes_in(&held_none, bytes_none.len()), true).unwrap()) };
            let mut keep = vec![0u64; n.div_ceil(64)];
            (0..n).filter(|r| r % 5 != 2).for_each(|r| keep[r / 64] |= 1 << (r % 64));
            let mut bits = vec![0u64; added.div_ceil(64)];
            (0..added).filter(|p| p % 4 != 0).for_each(|p| bits[p / 64] |= 1 << (p % 64));
            let a = folded(&seg, None, &[(&owned, None)]);
            assert!(a == folded(&seg, None, &[(&borrowed, None)]), "{name}: every row");
            assert!(Segment::from_bytes(bytes_in(&words_of(&a.0), a.0.len())).is_ok(), "{name}");
            let b = folded(&seg, Some(&keep), &[(&owned, Some(&bits)), (&none, None)]);
            assert!(b == folded(&seg, Some(&keep), &[(&borrowed, Some(&bits)), (&borrowed_none, None)]), "{name}: some rows");
        }
    }

    /// The bytes of `seg` folded with `keep` and `batches`, and where each row came from.
    fn folded<'s>(seg: &'s Segment<'s>, keep: Option<&[u64]>, batches: &[(&'s Extra, Option<&[u64]>)]) -> (Vec<u8>, Vec<crate::Source>) {
        let fold = seg.fold(keep, batches);
        let mut out = vec![0u64; fold.len().div_ceil(8)];
        fold.write(bytes_in_mut(&mut out, fold.len())).unwrap();
        (bytes_in(&out, fold.len()).to_vec(), (0..fold.rows()).map(|i| fold.source(i)).collect())
    }

    /// `from_bytes` refuses, without a panic or a read past the end, bytes that are not an
    /// `Extra` of this segment as `to_bytes` writes them: every case its documentation names,
    /// with and without the checksum read (the bytes resealed after each change, so the checksum
    /// does not decide it). A byte flipped anywhere is refused where the checksum is read; where it
    /// is not, it is taken only where the structure still holds, and then searches and folds read
    /// it without a panic.
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn extra_bytes_refusals() {
        use crate::BuildOptions;
        let (n, added, d) = (800, 41, 64); // (41 rows: order and given end in padding)
        let base = BuildOptions { lists: 8, levels: vec![32, 32], sketch: Some(32), ..Default::default() };
        let rows = cluster_rows(n + added, d, 0xdead_beef);
        let words = built_words(&rows, n, d, &base);
        let seg = Segment::from_bytes(bytes_in(&words, words.len() * 8)).unwrap();
        assert!(seg.sketch_bytes() > 0 && seg.levels.len() == 2);
        let owned = added_rows(&seg, &rows[n * d..], d, n);
        let bytes = owned.to_bytes();
        let len = bytes.len();
        let shape = Shape::of(&seg);
        let (head, lists, nl) = (shape.head(), seg.lists(), shape.levels.len());
        let sections = extra_sections(added, lists, &shape).unwrap();
        let starts: Vec<usize> = sections.iter().scan(head, |at, &s| Some(std::mem::replace(at, *at + s.next_multiple_of(8)))).collect();
        let refused = |b: &[u8], what: &str| refused_by(&seg, b, what);
        // SAFETY (each read below): the words outlive the Extra, and are not changed while it lives.
        let held = words_of(&bytes);
        assert!(unsafe { Extra::from_bytes(&seg, bytes_in(&held, len), true) }.is_ok());
        // Changes to the header and the sections, each resealed.
        let change = |at: usize, new: &[u8], what: &str| {
            let mut b = bytes.clone();
            b[at..][..new.len()].copy_from_slice(new);
            reseal_extra(&seg, added, &mut b);
            refused(&b, what);
        };
        // (and each of the sections read whole by from_bytes, against its checksum alone)
        let slots_at = starts[7 + 2 * nl];
        for slot in [SLOT_HEAD, SLOT_OFF, SLOT_ORDER, SLOT_GIVEN] {
            let mut b = bytes.clone();
            b[slots_at + 8 * slot] ^= 1;
            let c = check::crc(&[&b[..len - 8]]) as u64;
            b[len - 8..].copy_from_slice(&c.to_le_bytes());
            refused(&b, &format!("{} against its checksum", EXTRA_SLOT_NAMES[slot]));
        }
        let w = |i: usize| u64::from_le_bytes(bytes[8 * i..][..8].try_into().unwrap());
        change(0, b"PROVEXT2", "magic");
        change(8, &2u64.to_le_bytes(), "version");
        for (i, what) in [(2, "rows"), (3, "lists"), (4, "dimensions"), (5, "metric"), (6, "levels"), (7, "sketch bytes")] {
            for v in [w(i) + 1, w(i).wrapping_sub(1), u64::MAX, 1 << 40, 1 << 61] {
                change(8 * i, &v.to_le_bytes(), &format!("{what} {v}"));
            }
        }
        for i in 0..4 * nl {
            change(8 * (EXTRA_FIXED + i), &(w(EXTRA_FIXED + i) ^ 1).to_le_bytes(), &format!("level word {i}"));
        }
        for bmax in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, -f64::MIN_POSITIVE] {
            change(64, &bmax.to_le_bytes(), &format!("bmax {bmax}"));
        }
        let off_at = |l: usize| starts[0] + 8 * l;
        let off = |l: usize| u64::from_le_bytes(bytes[off_at(l)..][..8].try_into().unwrap());
        change(off_at(0), &1u64.to_le_bytes(), "offsets from 1");
        change(off_at(lists), &(added as u64 - 1).to_le_bytes(), "offsets to rows - 1");
        change(off_at(lists), &(added as u64 + 1).to_le_bytes(), "offsets to rows + 1");
        change(off_at(1), &u64::MAX.to_le_bytes(), "an offset past the rows");
        let l = (1..lists).find(|&l| off(l) < off(l + 1)).unwrap();
        change(off_at(l), &(off(l + 1) + 1).to_le_bytes(), "falling offsets");
        let (order_at, given_at) = (starts[2], starts[3]);
        let order = |i: usize| u32::from_le_bytes(bytes[order_at + 4 * i..][..4].try_into().unwrap());
        change(order_at, &[bytes[order_at + 4..][..4].to_vec(), bytes[order_at..][..4].to_vec()].concat(), "order swapped, given not");
        change(order_at, &(added as u32).to_le_bytes(), "order past the rows");
        change(order_at, &u32::MAX.to_le_bytes(), "order far past the rows");
        change(given_at, &bytes[given_at + 4..][..4].to_vec(), "given twice the same");
        change(given_at + 4 * order(0) as usize, &(1u32).to_le_bytes(), "given not order's inverse");
        let pads: Vec<Range<usize>> = sections.iter().zip(&starts).map(|(&s, &at)| at + s..(at + s).next_multiple_of(8)).collect();
        assert!(pads[2].len() == 4 && pads[3].len() == 4, "order and given end in padding");
        for (i, pad) in pads.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
            change(pad.start, &[1], &format!("section {i}'s padding"));
            change(pad.end - 1, &[0x80], &format!("section {i}'s padding"));
        }
        // The length: cut at every 8th byte and just short, and one byte and one word too long.
        for cut in (0..len).step_by(8).chain([len - 1, len - 7]) {
            refused(&bytes[..cut], &format!("cut to {cut} bytes"));
        }
        refused(&[&bytes[..], &[0]].concat(), "one byte too long");
        refused(&[&bytes[..], &[0; 8]].concat(), "one word too long");
        // At an address 4 past alignment.
        let mut shifted = vec![0u64; len / 8 + 1];
        bytes_in_mut(&mut shifted, len + 4)[4..].copy_from_slice(&bytes);
        for check_sum in [true, false] {
            let got = unsafe { Extra::from_bytes(&seg, &bytes_in(&shifted, len + 4)[4..], check_sum) };
            assert!(got.err().is_some_and(|e| e.contains("aligned")), "misaligned");
        }
        // Rows of another segment: another dimension, other lists, levels, bits, metric, sketches.
        for (what, dd, o) in [
            ("dimension", 48, BuildOptions { levels: vec![16, 32], ..base.clone() }),
            ("lists", d, BuildOptions { lists: 9, ..base.clone() }),
            ("levels", d, BuildOptions { levels: vec![16, 48], ..base.clone() }),
            ("bits", d, BuildOptions { bits: vec![8, 4], rest: 0.0, ..base.clone() }),
            ("metric", d, BuildOptions { metric: Metric::Cosine, ..base.clone() }),
            ("no sketches", d, BuildOptions { sketch: Some(0), ..base.clone() }),
        ] {
            let rows_b = cluster_rows(n, dd, 0xfeed);
            let words_b = built_words(&rows_b, n, dd, &o);
            let other = Segment::from_bytes(bytes_in(&words_b, words_b.len() * 8)).unwrap();
            for check_sum in [true, false] {
                let got = unsafe { Extra::from_bytes(&other, bytes_in(&held, len), check_sum) };
                assert!(got.err().is_some_and(|e| e.contains("another segment")), "another segment's {what}");
            }
            // (and the other way round)
            let theirs = added_rows(&other, &rows_b[..5 * dd], dd, n).to_bytes();
            refused_by(&seg, &theirs, &format!("rows of another segment's {what}"));
        }
        // Every byte flipped, a bit at a time: refused with the checksum. Without it, refused where
        // from_bytes reads (the header, the offsets, order, given, padding, and their checksums);
        // taken elsewhere, and then found by the first search or fold that reads the damaged unit
        // (a search for the damaged row itself, of every list, reads it to every level), and
        // never a panic or a wrong row.
        let (mut taken, mut flips) = (0usize, 0usize);
        let mut b = bytes.clone();
        let place = |region: usize, at: usize, size: usize| (at - starts[region]) / size; // (the row a byte of a section is of)
        let far: Vec<f32> = rows[..d].iter().map(|&x| (x + 2.0) * 1e34).collect(); // (too far for bounds: every row back)
        for at in 0..len {
            for bit in [0x01u8, 0x80] {
                flips += 1;
                b[at] ^= bit;
                let held = words_of(&b);
                assert!(unsafe { Extra::from_bytes(&seg, bytes_in(&held, len), true) }.is_err(), "byte {at} ^ {bit:#x} taken with the checksum");
                let got = unsafe { Extra::from_bytes(&seg, bytes_in(&held, len), false) };
                let how = format!("byte {at} ^ {bit:#x}: {:?}", got.as_ref().err());
                let inside = |region: usize| (starts[region]..starts[region] + sections[region]).contains(&at);
                let read_whole = at < head || inside(0) || inside(2) || inside(3) || pads.iter().any(|r| r.contains(&at)) || [SLOT_HEAD, SLOT_OFF, SLOT_ORDER, SLOT_GIVEN].iter().any(|&slot| (slots_at + 8 * slot..slots_at + 8 * slot + 8).contains(&at));
                assert_eq!(got.is_ok(), !read_whole, "{how}");
                let Ok(e) = got else {
                    b[at] ^= bit;
                    continue;
                };
                taken += 1;
                assert_eq!(e.to_bytes()[..len - 8], b[..len - 8], "{how}: written again");
                // The unit a damaged byte is in, if a row's: (row, level).
                let unit = if inside(1) {
                    Some((place(1, at, 8), nl - 1))
                } else if let Some(li) = (0..nl).find(|&li| inside(4 + li)) {
                    Some((place(4 + li, at, 16), li))
                } else if let Some(li) = (0..nl).find(|&li| inside(4 + nl + li)) {
                    Some((place(4 + nl + li, at, level_bytes(shape.levels[li])), li))
                } else if inside(6 + 2 * nl) {
                    let u = place(6 + 2 * nl, at, 4);
                    Some((u / nl, u % nl))
                } else {
                    None
                };
                let q = &rows[(n + owned.given(unit.map_or(at % added, |u| u.0))) * d..][..d];
                let want = unit.map(|(row, level)| Damage::Added { also: 0, row, level });
                let mut sc = Scratch::default();
                let hits = seg.search_also(q, 10, 0, Tolerance::default(), None, 1.0, &[(&e, None)], &mut sc);
                assert!(sc.damage() == want && hits.is_empty() == want.is_some(), "{how}: search {:?}, {} rows", sc.damage(), hits.len());
                let hits = seg.within_also(q, near_upper(&seg, q, &owned), Tolerance::default(), None, &[(&e, None)], &mut sc);
                assert!(sc.damage() == want && hits.is_empty() == want.is_some(), "{how}: within {:?}, {} rows", sc.damage(), hits.len());
                for (probes, tail) in [(2, 0.5), (0, 0.5)] {
                    let hits = seg.search_also(q, 10, probes, Tolerance::default(), None, tail, &[(&e, None)], &mut sc);
                    assert!(sc.damage().is_none() || sc.damage() == want, "{how}: {:?}", sc.damage());
                    assert!(hits.is_empty() == sc.damage().is_some(), "{how}");
                }
                // (every row back, unbounded: the ids whole)
                let ids_slot = (slots_at + 8 * SLOT_IDS..slots_at + 8 * SLOT_IDS + 8).contains(&at);
                let hits = seg.search_also(&far, 10, 0, Tolerance::default(), None, 1.0, &[(&e, None)], &mut sc);
                let ids_damaged = inside(1) || ids_slot;
                assert!(sc.damage() == ids_damaged.then_some(Damage::AddedSection { also: 0, section: "ids" }) && hits.is_empty() == ids_damaged, "{how}: every row {:?}", sc.damage());
                // A fold checks every row and the sketches.
                let sketch_damaged = inside(4 + 2 * nl) || inside(5 + 2 * nl) || [SLOT_SKETCH, SLOT_SKETCH_NUMBERS].iter().any(|&slot| (slots_at + 8 * slot..slots_at + 8 * slot + 8).contains(&at));
                let fold = seg.fold(None, &[(&e, None)]);
                let mut out = vec![0u64; fold.len().div_ceil(8)];
                let wrote = fold.write(bytes_in_mut(&mut out, fold.len()));
                assert!(wrote.is_err() == (unit.is_some() || sketch_damaged), "{how}: fold {wrote:?}");
                if let Err(err) = wrote {
                    assert!(err.kind() == std::io::ErrorKind::InvalidData && err.to_string().starts_with("calipers added rows (batch 0)"), "{how}: {err}");
                }
                b[at] ^= bit;
            }
        }
        assert!(taken > 0 && taken < flips, "{taken} of {flips}");
    }

    /// The upper bound of the nearest row to `q` among `seg`'s and `extra`'s: a radius that
    /// keeps the row `q` is.
    fn near_upper(seg: &Segment, q: &[f32], extra: &Extra) -> f64 {
        seg.search_also(q, 1, 0, Tolerance::default(), None, 1.0, &[(extra, None)], &mut Scratch::default())[0].upper
    }

    /// `from_bytes` on `seg` refuses `b`, with and without the checksum read.
    fn refused_by(seg: &Segment, b: &[u8], what: &str) {
        for check_sum in [true, false] {
            let held = words_of(b);
            // SAFETY: `held` outlives the Extra, if any, and is not changed.
            assert!(unsafe { Extra::from_bytes(seg, bytes_in(&held, b.len()), check_sum) }.is_err(), "{what} (checksum {check_sum}): taken");
        }
    }

    /// A few rows of a small segment (with a 4-bit level and sketches) written as bytes and read
    /// back: the same answers and bytes, and a cut, misaligned or damaged copy refused. Small
    /// enough to run under Miri.
    #[test]
    fn extra_bytes_small_round_trip() {
        fn send_sync<T: Send + Sync>() {}
        send_sync::<Extra>();
        let (n, added, d) = if cfg!(miri) { (24, 5, 40) } else { (48, 5, 64) };
        let o = crate::BuildOptions { lists: 2, levels: vec![if cfg!(miri) { 16 } else { 32 }, 32], bits: vec![8, 4], rest: 0.0, sketch: Some(16), ..Default::default() };
        let rows = cluster_rows(n + added, d, 0x0dd_ba11);
        let words = built_words(&rows, n, d, &o);
        let seg = Segment::from_bytes(bytes_in(&words, words.len() * 8)).unwrap();
        assert!(seg.sketch_bytes() > 0 && seg.levels[1].bits == 4);
        let owned = added_rows(&seg, &rows[n * d..], d, n);
        let bytes = extra_bytes(&owned);
        let len = bytes.len();
        let mut held = words_of(&bytes);
        {
            // SAFETY: `held` outlives the Extra and is not changed while it lives.
            let borrowed = unsafe { Extra::from_bytes(&seg, bytes_in(&held, len), true) }.unwrap();
            assert!(borrowed.rows() == added && borrowed.order() == owned.order() && borrowed.ids() == owned.ids() && extra_bytes(&borrowed) == bytes);
            for q in [&rows[n * d..][..d], &rows[..d]] {
                for mask in [None, Some(&[0b10110u64][..])] {
                    let a = seg.search_also(q, 3, 0, Tolerance::default(), None, 1.0, &[(&owned, mask)], &mut Scratch::default());
                    let b = seg.search_also(q, 3, 0, Tolerance::default(), None, 1.0, &[(&borrowed, mask)], &mut Scratch::default());
                    assert_eq!(a, b);
                }
            }
            // SAFETY: as above.
            assert!(unsafe { Extra::from_bytes(&seg, bytes_in(&held, len - 8), false) }.is_err(), "cut");
            let mut shifted = vec![0u64; len / 8 + 1];
            bytes_in_mut(&mut shifted, len + 4)[4..].copy_from_slice(&bytes);
            // SAFETY: as above.
            assert!(unsafe { Extra::from_bytes(&seg, &bytes_in(&shifted, len + 4)[4..], false) }.is_err(), "misaligned");
        }
        // A byte of the first row's codes at the last level, damaged: refused with the checksum;
        // without, taken, and a search that reads it says so and returns nothing.
        let (starts, _) = extra_layout(&seg, added);
        bytes_in_mut(&mut held, len)[starts[4 + 2 + 1]] ^= 4;
        // SAFETY: as above.
        assert!(unsafe { Extra::from_bytes(&seg, bytes_in(&held, len), true) }.is_err(), "damaged");
        let damaged = unsafe { Extra::from_bytes(&seg, bytes_in(&held, len), false) }.unwrap();
        let q = &rows[(n + owned.given(0)) * d..][..d];
        let mut sc = Scratch::default();
        let hits = seg.search_also(q, 3, 0, Tolerance::default(), None, 1.0, &[(&damaged, None)], &mut sc);
        assert!(hits.is_empty() && sc.damage() == Some(Damage::Added { also: 0, row: 0, level: 1 }), "{:?}", sc.damage());
    }

    /// Rows added since, read from bytes and damaged in each kind of unit (a row's codes and its
    /// numbers at each level, its id, its stored check), are found so by every search that reads
    /// them (of every list, of some, under a sparse filter that reads the kept rows, within a
    /// radius): it returns no rows and names the unit and the batch. The offsets and the ids,
    /// damaged after they were read (as by a page read again from a damaged disk), are found by
    /// the next search, before it reads either. A fold refuses them too. Undamaged, they answer
    /// as the rows gathered in memory do (`extra_bytes_round_trip`).
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn extra_bytes_damage_is_found() {
        let (n, added, d) = (2600, 300, 96);
        for (ci, (name, o)) in extra_configs().iter().enumerate() {
            let rows = cluster_rows(n + added, d, 0x2545_f491 + ci as u64);
            let words = built_words(&rows, n, d, o);
            let seg = Segment::from_bytes(bytes_in(&words, words.len() * 8)).unwrap();
            let nl = seg.levels.len();
            let owned = added_rows(&seg, &rows[n * d..], d, n);
            let none = Extra::new(&seg, 0, |_| unreachable!());
            let bytes = owned.to_bytes();
            let len = bytes.len();
            let (starts, _) = extra_layout(&seg, added);
            let shape = Shape::of(&seg);
            let mut sparse = vec![0u64; n.div_ceil(64)];
            (0..n).step_by(13).for_each(|p| sparse[p / 64] |= 1 << (p % 64));
            let far: Vec<f32> = rows[..d].iter().map(|&x| (x + 2.0) * 1e34).collect();
            // Every search a damaged unit of row p at a level must be found by.
            let found = |e: &Extra, p: usize, want: Damage, what: &str| {
                let q = &rows[(n + owned.given(p)) * d..][..d];
                let also = [(&none, None), (e, None)];
                let mut sc = Scratch::default();
                let lists = seg.lists();
                for (include, probes, tail) in [(None, 0, 1.0), (None, lists / 3, 1.0), (Some(&sparse[..]), 0, 1.0), (Some(&sparse[..]), lists / 3, 1.0)] {
                    let hits = seg.search_also(q, 10, probes, Tolerance::default(), include, tail, &also, &mut sc);
                    assert!(hits.is_empty() && sc.damage() == Some(want), "{name}, {what}: {probes} lists, filter {}: {:?}", include.is_some(), sc.damage());
                }
                let hits = seg.within_also(q, near_upper(&seg, q, &owned), Tolerance::default(), None, &also, &mut sc);
                assert!(hits.is_empty() && sc.damage() == Some(want), "{name}, {what}: within {:?}", sc.damage());
                assert!(want.to_string().starts_with("calipers added rows (batch 1): "), "{want}");
            };
            let p = 7;
            for li in 0..nl {
                let lb = level_bytes(shape.levels[li]);
                for (what, at) in [("codes", starts[4 + nl + li] + p * lb + lb / 2), ("numbers", starts[4 + li] + 16 * p + 5), ("check", starts[6 + 2 * nl] + 4 * (p * nl + li) + 1)] {
                    let mut b = bytes.clone();
                    b[at] ^= 0x10;
                    let held = words_of(&b);
                    // SAFETY: `held` outlives the Extra and is not changed.
                    let e = unsafe { Extra::from_bytes(&seg, bytes_in(&held, len), false) }.unwrap();
                    found(&e, p, Damage::Added { also: 1, row: p, level: li }, &format!("level {li}'s {what}"));
                    let fold = seg.fold(None, &[(&none, None), (&e, None)]);
                    let mut out = vec![0u64; fold.len().div_ceil(8)];
                    assert!(fold.write(bytes_in_mut(&mut out, fold.len())).unwrap_err().to_string() == Damage::Added { also: 1, row: p, level: li }.to_string(), "{name}");
                }
            }
            let mut b = bytes.clone();
            b[starts[1] + 8 * p + 2] ^= 0x01;
            let held = words_of(&b);
            // SAFETY: as above.
            let e = unsafe { Extra::from_bytes(&seg, bytes_in(&held, len), false) }.unwrap();
            found(&e, p, Damage::Added { also: 1, row: p, level: nl - 1 }, "id");
            let mut sc = Scratch::default();
            // (a query too far for bounds returns every row, its ids read whole; under cosine the
            // query is made a unit, and no query is)
            let unbounded = shape.metric == Metric::L2;
            assert!(!unbounded || seg.search_also(&far, 10, 0, Tolerance::default(), None, 1.0, &[(&none, None), (&e, None)], &mut sc).is_empty() && sc.damage() == Some(Damage::AddedSection { also: 1, section: "ids" }), "{name}: every row back");
            if seg.sketch_bytes() > 0 {
                for (section, at) in [("sketches", starts[4 + 2 * nl] + 3), ("sketches' numbers", starts[5 + 2 * nl] + 6)] {
                    let mut b = bytes.clone();
                    b[at] ^= 0x01;
                    let held = words_of(&b);
                    // SAFETY: as above.
                    let e = unsafe { Extra::from_bytes(&seg, bytes_in(&held, len), false) }.unwrap();
                    let fold = seg.fold(None, &[(&none, None), (&e, None)]);
                    let mut out = vec![0u64; fold.len().div_ceil(8)];
                    assert_eq!(fold.write(bytes_in_mut(&mut out, fold.len())).unwrap_err().to_string(), Damage::AddedSection { also: 1, section }.to_string(), "{name}");
                    // (no search reads them)
                    assert!(!seg.search_also(&rows[..d], 10, 0, Tolerance::default(), None, 1.0, &[(&e, None)], &mut sc).is_empty() && sc.damage().is_none());
                }
            }
            // Damaged after they were read: the offsets (in their order, and past the rows) and the ids.
            let held = words_of(&bytes);
            let lists = seg.lists();
            for (what, l, value) in [("an offset moved", lists / 2, None), ("an offset past the rows", lists / 2, Some(u64::MAX)), ("the last offset", lists, Some(0))] {
                // SAFETY: as above.
                let mut e = unsafe { Extra::from_bytes(&seg, bytes_in(&held, len), false) }.unwrap();
                let mut off = e.off.to_vec();
                off[l] = value.unwrap_or(off[l] ^ 1);
                e.off = Buf::Owned(off);
                let q = &rows[n * d..][..d];
                for probes in [0, 3] {
                    let mut sc = Scratch::default();
                    assert!(seg.search_also(q, 10, probes, Tolerance::default(), Some(&sparse), 1.0, &[(&none, None), (&e, None)], &mut sc).is_empty() && sc.damage() == Some(Damage::AddedSection { also: 1, section: "offsets" }), "{name}: {what}");
                    assert!(seg.within_also(q, 1.0, Tolerance::default(), None, &[(&none, None), (&e, None)], &mut sc).is_empty() && sc.damage() == Some(Damage::AddedSection { also: 1, section: "offsets" }), "{name}: {what}");
                }
            }
            // SAFETY: as above.
            let mut e = unsafe { Extra::from_bytes(&seg, bytes_in(&held, len), false) }.unwrap();
            let mut ids = e.ids.to_vec();
            ids[p] ^= 1 << 40;
            e.ids = Buf::Owned(ids);
            found(&e, p, Damage::Added { also: 1, row: p, level: nl - 1 }, "an id damaged after");
            assert!(!unbounded || seg.search_also(&far, 10, 0, Tolerance::default(), None, 1.0, &[(&none, None), (&e, None)], &mut sc).is_empty() && sc.damage() == Some(Damage::AddedSection { also: 1, section: "ids" }), "{name}: every row back");
            // Undamaged, through the same searches: no damage, and the rows gathered in memory's answers.
            // SAFETY: as above.
            let e = unsafe { Extra::from_bytes(&seg, bytes_in(&held, len), false) }.unwrap();
            for q in [&rows[(n + owned.given(p)) * d..][..d], &far[..]] {
                for (include, probes) in [(None, 0), (Some(&sparse[..]), 0), (Some(&sparse[..]), seg.lists() / 3)] {
                    let a = seg.search_also(q, 10, probes, Tolerance::default(), include, 1.0, &[(&none, None), (&owned, None)], &mut sc);
                    let b = seg.search_also(q, 10, probes, Tolerance::default(), include, 1.0, &[(&none, None), (&e, None)], &mut sc);
                    assert!(a == b && !b.is_empty() && sc.damage().is_none(), "{name}");
                }
            }
        }
    }
}
