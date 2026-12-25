//! calipers: a nearest-neighbour search kernel whose answers come with bounds.
//!
//! A segment holds, for every row, int8 codes of the vector in a PCA basis, split into levels, and
//! a few numbers that say how wrong each level's code can be. From those the kernel computes, for
//! any query, a lower and an upper bound on the true squared distance of a row without seeing the
//! row's vector. A search scans the first level of every list, drops each row as soon as its lower
//! bound is above the k-th smallest upper bound, reads deeper levels only for the rest, and returns
//! every row it could not drop, nearest lower bound first. That set always contains the true top k
//! of the lists it scanned; scanning all lists makes the search exact once the host has scored the
//! few rows returned.
//!
//! The kernel holds no files, locks or vectors. It builds a segment into bytes the host stores,
//! reads a segment from bytes the host owns, and names rows by the host's ids.

mod build;
mod check;
mod model;
mod fold;
#[cfg(miri)]
mod miri;
mod scan;

pub use build::{build, build_rows, build_to, nearest_rows, BuildOptions, Rows};
pub use fold::{Fold, Source};
pub use model::{Model, Reencoder, MODEL_VERSION};
pub use scan::{rotates_short, Added, Encoded, Extra, Hit, Scratch, Tail, Tolerance};
#[cfg(feature = "pages")]
pub use scan::touched;

use std::io;

/// Segments with a level of 4-bit codes: a level's header word carries its codes' bits beside its
/// width. Readers of the format before refuse them by this word.
const MAGIC: u64 = u64::from_le_bytes(*b"PROVEN05");
/// Segments whose levels are all int8: the format before 4-bit levels, its header word for a level
/// its width alone, laid out as `MAGIC`'s with every level at 8 bits. Builds with no level of 4
/// bits still write it, byte for byte as before, so readers of that format still read them.
const MAGIC_04: u64 = u64::from_le_bytes(*b"PROVEN04");
/// Segments whose rows lie in records: each row's numbers for every level, then its codes for
/// every level, side by side (see `layout`), where the other formats keep a section a level. A
/// search reads the levels of a row past its sketch from one page, not a page a level. Level words
/// are `MAGIC`'s. Builds with sketches wrote it before `MAGIC_08`; it is read as before.
const MAGIC_06: u64 = u64::from_le_bytes(*b"PROVEN06");
/// `MAGIC_06`'s layout with read checks: four more sections after its table's (`check`), holding
/// a checksum for every unit of bytes a search reads (CRC-32C, or sums for the rows, sketch blocks
/// and centres: `CheckKind`), which a search checks as it reads the unit.
/// Its first 12 + 4 levels sections are `MAGIC_06`'s, byte for byte: a reader of that format reads
/// it as such if the magic says so (and checks nothing). Builds wrote it before `MAGIC_09`.
const MAGIC_07: u64 = u64::from_le_bytes(*b"PROVEN07");
/// Segments whose rows lie in records as in `MAGIC_06` (its 12 + 4 levels sections, laid out the
/// same), and whose rows' first level lies a second time in two sections of its own after them,
/// its codes and its numbers row after row as in `MAGIC_04`. A search that sweeps the first level
/// of whole lists (an exact search, one that proves, a list read before there is a bar) reads it
/// there: in the records those 144 bytes a row (Cohere's embeddings) lie among 560, and an exact
/// search that read them there took 2.4 times as long. A search reads a row past its sketch, and a
/// row past its first level, from its record: every level of it from one page. Level words are
/// `MAGIC`'s. Builds with sketches write it.
const MAGIC_08: u64 = u64::from_le_bytes(*b"PROVEN08");
/// `MAGIC_08`'s layout with read checks, as `MAGIC_07` is `MAGIC_06`'s: the same four sections,
/// after its table's 14 + 4 levels (which are `MAGIC_08`'s, byte for byte), the same units with
/// the same checksums. A row's first level is one unit in both its places, which hold the same
/// bytes: one checksum, checked in whichever place a search reads it.
const MAGIC_09: u64 = u64::from_le_bytes(*b"PROVEN09");
/// `MAGIC_09`'s layout (its table's sections, byte for byte, the read checks' four included) and
/// one more section after them: the basis's int16 copy (`scan::ShortBasis`: its proved |E|, a
/// scale a row, the codes), which the build makes from the f32 basis
/// (`BuildOptions::short_basis`) and the read checks cover (`check::SHORT_BASIS`). A search that may
/// rotate with it reads it once its host has locked its pages and the kernel has checked it
/// (`Segment::trust_short_basis`). Readers of `MAGIC_09` refuse it by its magic.
const MAGIC_10: u64 = u64::from_le_bytes(*b"PROVEN10");
/// Header words before the section table.
const FIXED: usize = 24;
const MAX_LEVELS: usize = 8;

/// Every magic this reader reads.
const MAGICS: [u64; 7] = [MAGIC, MAGIC_04, MAGIC_06, MAGIC_07, MAGIC_08, MAGIC_09, MAGIC_10];

/// Whether a segment of this magic keeps read checks.
fn checked_magic(magic: u64) -> bool {
    magic == MAGIC_07 || magic == MAGIC_09 || magic == MAGIC_10
}

/// Sections in the table of a segment of this magic and `nl` levels: its layout's, then the read
/// checks', then the int16 basis's (`MAGIC_10`).
pub(crate) fn table_sections(magic: u64, nl: usize) -> usize {
    build::Layout::of(magic).sections(nl) + if checked_magic(magic) { check::SECTIONS } else { 0 } + (magic == MAGIC_10) as usize
}

/// The read checks a segment keeps (`Segment::check_kind`), chosen at its build
/// (`BuildOptions::checks`, `BuildOptions::check_sums`) and kept by its folds and by the
/// reencoder of its model, so a segment made again has the build's format and length.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CheckKind {
    /// None: a segment of a format before `MAGIC_07`, or built without `checks`.
    None,
    /// A CRC-32C of every unit a search reads.
    Crc,
    /// Sums of the rows, sketch blocks and centres (see `check`), a CRC-32C of the rest.
    Sums,
}

/// Bytes a search read that do not match their stored checksum (`Scratch::damage`): the search
/// returned nothing (an empty list), and the host should treat the segment as damaged (as an
/// ERROR for the query, and the cache file as one to make again).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Damage {
    /// A section read whole (its name).
    Section(&'static str),
    /// A list's offsets, or (`sketches`) its sketch blocks.
    List { list: usize, sketches: bool },
    /// A row's numbers and codes at a level (with its id, at the last level), in the segment's row
    /// order; `copy` for a second copy (in the copies' order).
    Row { row: usize, level: usize, copy: bool },
    /// Rows added since, read from bytes (`Extra::from_bytes`): a row's numbers and codes at a
    /// level (with its id, at the last level), the row by its place among them (the order of
    /// `Extra::ids`). `also` is their place among the batches the search or fold was given: the
    /// host makes those bytes again (or drops them).
    Added { also: usize, row: usize, level: usize },
    /// Rows added since, read from bytes: a section read whole (its name: the offsets, the ids,
    /// the sketches or their numbers).
    AddedSection { also: usize, section: &'static str },
}

impl std::fmt::Display for Damage {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Damage::Section(name) => write!(f, "calipers segment: the {name} do not match their checksum"),
            Damage::List { list, sketches: false } => write!(f, "calipers segment: list {list}'s offsets do not match their checksum"),
            Damage::List { list, sketches: true } => write!(f, "calipers segment: list {list}'s sketches do not match their checksum"),
            Damage::Row { row, level, copy } => write!(f, "calipers segment: {} {row} at level {level} does not match its checksum", if *copy { "copy" } else { "row" }),
            Damage::Added { also, row, level } => write!(f, "calipers added rows (batch {also}): row {row} at level {level} does not match its checksum"),
            Damage::AddedSection { also, section } => write!(f, "calipers added rows (batch {also}): the {section} do not match their checksum"),
        }
    }
}

/// What a segment's distances mean.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Metric {
    /// Squared Euclidean distance between the vectors as given.
    L2 = 0,
    /// Rows and queries are scaled to unit length first, so the squared distance is 2 - 2 cos.
    Cosine = 1,
}

/// A segment read from bytes: every field is a view into them.
pub struct Segment<'a> {
    pub(crate) n: usize,
    pub(crate) d: usize,   // the vectors' dimension; the coded rotated coordinates are d rounded up to 16, or fewer
    pub(crate) cd: usize,  // leading rotated coordinates the centroids keep
    pub(crate) metric: Metric,
    pub(crate) kappa: f64, // how far the basis's rows are from orthonormal: |I - B B'|
    pub(crate) bmax: f64,  // the largest |row - mean|
    pub(crate) levels: Vec<Level<'a>>,
    pub(crate) mean: &'a [f32],
    pub(crate) basis: &'a [f32], // dp x d, row i is rotated coordinate i
    pub(crate) step: &'a [f32],  // rotated coordinate j ~ step[j] * code[j]
    /// The lists' centres, kept the way rows keep their first level: int8 codes of the leading `cd`
    /// coordinates and |centre|^2 / 2 (in a row's fourth number; the other three are zero), so
    /// ranking the lists is the same sweep as reading rows.
    pub(crate) cent: Level<'a>,
    pub(crate) off: &'a [u64],   // rows of list i are off[i]..off[i + 1]
    pub(crate) ids: &'a [u64],
    /// Some rows over again, each under a second list (see `BuildOptions::copies`).
    pub(crate) copies: Copies<'a>,
    /// The rows' sketches, if the segment was built with any (see `BuildOptions::sketch`).
    pub(crate) sketch: Option<Sketch<'a>>,
    /// The lists that hold no rows and no copies. A build can leave some (a centre no row chose
    /// keeps its place), and a query far from the data can rank them nearest: a search does not
    /// spend its lists on them, unless rows added since are filed there.
    pub(crate) empty: Vec<u32>,
    /// The basis rounded to f16, made by the first search that may use it (`scan::HalfBasis`):
    /// held here, never stored. (Read only where a kernel reads the copy: x86.)
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) half: std::sync::OnceLock<Option<scan::HalfBasis>>,
    /// The basis's int16 copy (`scan::ShortBasis`), where the segment keeps one (`MAGIC_10`).
    pub(crate) short: Option<scan::ShortBasis<'a>>,
    /// The centres' leading coordinates again, made by the first `encode` that may use them
    /// (`scan::Lead`): held here, never stored. (Made only where a kernel reads them: x86.)
    pub(crate) lead: std::sync::OnceLock<Option<scan::Lead>>,
    /// The stored checksums of what a search reads (`MAGIC_09`, `MAGIC_07`), if the segment keeps them.
    pub(crate) checks: Option<check::Checks<'a>>,
    /// The process that checked the stored basis once while its host kept it from changing
    /// (`Segment::trust_basis`), or 0: that process's searches read the basis without checking it
    /// again.
    pub(crate) trusted: std::sync::atomic::AtomicU32,
    /// The same for the int16 copy of the basis (`Segment::trust_short_basis`): that process's
    /// searches may rotate with it.
    pub(crate) trusted_short: std::sync::atomic::AtomicU32,
    /// The levels as a search reads them when it sweeps the first level of whole lists: `levels`,
    /// but the first from its own sections where the segment keeps it there too (`MAGIC_08`).
    pub(crate) swept: Vec<Level<'a>>,
    /// The rows' records, where a row's levels lie together (`records`): taken from the segment's
    /// bytes as a whole, not grown from a level's view of them.
    pub(crate) records: Option<&'a [u8]>,
}

/// A sign bit for each of a row's leading coordinates and four 16-bit numbers, sixteen rows to a
/// block: 16 bytes per eight coordinates (byte i is row i's bits of them), then the sixteen rows'
/// kappa, base, eps and rho in turn (`build::sketch` says what they are), in multiples of `units`.
/// Each list starts a block of its own; the lanes past its last row can pass no bar.
pub(crate) struct Sketch<'a> {
    pub dims: usize,    // leading coordinates with a bit each
    pub off: &'a [u64], // blocks of list i are off[i]..off[i + 1]
    pub blocks: &'a [u8],
    pub units: [f32; 4],
}

impl Sketch<'_> {
    pub(crate) fn block_bytes(&self) -> usize {
        2 * self.dims + 128
    }
}

/// The rows stored a second time, laid out as the rows are.
pub(crate) struct Copies<'a> {
    pub levels: Vec<Level<'a>>,
    pub off: &'a [u64], // copies under list i are off[i]..off[i + 1]
    pub ids: &'a [u64],
    pub src: &'a [u32], // the row each is a copy of
}

/// One run of rotated coordinates and what the rows keep for it.
#[derive(Clone, Copy)]
pub(crate) struct Level<'a> {
    pub lo: usize,
    pub hi: usize,
    /// Bits a code: 8 (an int8 a coordinate) or 4 (two coordinates a byte, see `Level::nibble`).
    /// The first level, and the centres, are always 8.
    pub bits: usize,
    /// Row r's codes are `codes[r * stride..][..bytes()]`, in list order.
    pub codes: &'a [i8],
    /// Per row: the sum of |code|; |rotated[lo..hi] - step * code| rounded up; |rotated[hi..]|
    /// rounded up; and |row - mean|^2 / 2 rounded down (the same in every level, kept beside the
    /// rest so a row costs one cache line). Row r's are `meta[r * mstride]`.
    pub meta: &'a [[f32; 4]],
    /// Rows.
    pub n: usize,
    /// Bytes from a row's codes to the next row's: `bytes()` where the level's codes lie in a
    /// section of their own, a row's record where a row's levels lie together (`MAGIC_06`,
    /// `MAGIC_08`).
    pub stride: usize,
    /// The same for the numbers, in fours of floats: 1, or a record's sixteenths.
    pub mstride: usize,
}

impl<'a> Level<'a> {
    /// A level whose codes and numbers lie in sections of their own, row after row.
    pub(crate) fn dense(lo: usize, hi: usize, bits: usize, codes: &'a [i8], meta: &'a [[f32; 4]]) -> Level<'a> {
        Level { lo, hi, bits, codes, meta, n: meta.len(), stride: (hi - lo) * bits / 8, mstride: 1 }
    }

    /// Bytes of codes a row: its width for int8 codes, half of it for 4-bit ones.
    #[inline(always)]
    pub fn bytes(&self) -> usize {
        (self.hi - self.lo) * self.bits / 8
    }

    /// Row r's codes.
    #[inline(always)]
    pub fn row(&self, r: usize) -> &'a [i8] {
        &self.codes[r * self.stride..][..self.bytes()]
    }

    /// Row r's numbers.
    #[inline(always)]
    pub fn num(&self, r: usize) -> &'a [f32; 4] {
        &self.meta[r * self.mstride]
    }

    /// Whether row after row lie side by side (no record between them).
    #[inline(always)]
    pub fn dense_rows(&self) -> bool {
        self.stride == self.bytes() && self.mstride == 1
    }
}

/// How a level of 4-bit codes packs them: byte i of a row's w / 2 holds the code of coordinate i
/// in its low four bits and that of coordinate i + w / 2 in its high four, each as code + 8 (codes
/// run from -7 to 7; a nibble of 0, -8, is never written but is read as such). Each half of the
/// coordinates is then the low or high nibbles of a run of bytes, in order: a kernel takes a run of
/// bytes apart with one mask and one shift, and the query's weights need no reordering.
pub(crate) const NIBBLE: i32 = 8;

/// Packs `codes` (a level's, w of them, -8..=7) as `NIBBLE` says into `out` (w / 2 bytes).
pub(crate) fn pack4(codes: &[i8], out: &mut [u8]) {
    let h = codes.len() / 2;
    assert!(codes.len() % 2 == 0 && out.len() == h && codes.iter().all(|&c| (-8..=7).contains(&c)));
    for (i, o) in out.iter_mut().enumerate() {
        *o = ((codes[i] as i32 + NIBBLE) as u8) | (((codes[h + i] as i32 + NIBBLE) as u8) << 4);
    }
}

/// The codes `pack4` packed into `packed` (w / 2 bytes), into `out` (w of them).
#[inline(always)]
pub(crate) fn unpack4(packed: &[i8], out: &mut [i8]) {
    let h = packed.len();
    assert!(out.len() == 2 * h);
    for (i, &b) in packed.iter().enumerate() {
        let b = b as u8;
        out[i] = ((b & 15) as i32 - NIBBLE) as i8;
        out[h + i] = ((b >> 4) as i32 - NIBBLE) as i8;
    }
}

/// Bytes of a row's record (`MAGIC_06`, `MAGIC_08`) whose levels keep `code_bytes` bytes of codes
/// each: four floats of numbers a level, then the codes, rounded up to 16 bytes.
pub(crate) fn record_bytes(code_bytes: impl Iterator<Item = usize>) -> usize {
    code_bytes.map(|w| 16 + w).sum::<usize>().next_multiple_of(16)
}

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("calipers segment: {what}"))
}

/// A typed view of a section, checked for bounds and alignment.
fn view<'a, T>(bytes: &'a [u8], table: &[u64], section: usize) -> io::Result<&'a [T]> {
    let (off, len) = (table[2 * section] as usize, table[2 * section + 1] as usize);
    let size = len.checked_mul(size_of::<T>()).ok_or_else(|| bad("section length"))?;
    let end = off.checked_add(size).ok_or_else(|| bad("section offset"))?;
    if end > bytes.len() || (bytes.as_ptr() as usize + off) % align_of::<T>() != 0 {
        return Err(bad("section out of bounds or misaligned"));
    }
    // SAFETY: in bounds and aligned (checked above); T is plain data valid for any bit pattern.
    Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().add(off).cast::<T>(), len) })
}

/// A strided view of a level's codes or numbers in records: `n` rows (the section's count), row r's
/// `each` elements of T at the section's offset plus `r * stride` bytes. Checked for bounds and
/// alignment.
fn strided<'a, T>(bytes: &'a [u8], table: &[u64], section: usize, stride: usize, each: usize) -> io::Result<&'a [T]> {
    let (off, n) = (table[2 * section] as usize, table[2 * section + 1] as usize);
    if stride % size_of::<T>() != 0 || each * size_of::<T>() > stride {
        return Err(bad("a record's stride"));
    }
    let len = if n == 0 { 0 } else { (n - 1).checked_mul(stride / size_of::<T>()).and_then(|x| x.checked_add(each)).ok_or_else(|| bad("section length"))? };
    let end = len.checked_mul(size_of::<T>()).and_then(|x| x.checked_add(off)).ok_or_else(|| bad("section offset"))?;
    if end > bytes.len() || (bytes.as_ptr() as usize + off) % align_of::<T>() != 0 {
        return Err(bad("records out of bounds or misaligned"));
    }
    // SAFETY: in bounds and aligned (checked above); T is plain data valid for any bit pattern.
    Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().add(off).cast::<T>(), len) })
}

/// Where a segment's ids lie, (byte offset, count), from its first `HEAD_BYTES` bytes alone: what a
/// host that stores the segment in pieces reads to name its rows without reading the rest.
pub fn ids_at(head: &[u8]) -> io::Result<(usize, usize)> {
    let word = |i: usize| head.get(8 * i..8 * i + 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()) as usize).ok_or_else(|| bad("too short"));
    if !MAGICS.contains(&(word(0)? as u64)) {
        return Err(bad("not a segment"));
    }
    Ok((word(FIXED + 12)?, word(FIXED + 13)?))
}

/// Bytes of a segment's start that hold what `ids_at` reads.
pub const HEAD_BYTES: usize = 8 * (FIXED + 14);

/// Whether the segment that starts with `head` (its first 8 bytes at least) keeps read checks, by
/// its magic (`PROVEN07`, `PROVEN09` or `PROVEN10`; `Segment::checked` once it is read): for a host that keeps
/// data of its own beside the segment, with checksums of its own only where the segment's searches
/// check what they read, and must know which before it reads the segment.
pub fn checks_at(head: &[u8]) -> bool {
    head.get(..8).is_some_and(|m| checked_magic(u64::from_le_bytes(m.try_into().unwrap())))
}

/// Makes a segment's read checks (`MAGIC_07`, `MAGIC_09`, `MAGIC_10`) again, of the kind it has, after its host
/// changed bytes they cover: a host that builds with each row named by its place and writes its own
/// ids in after (at `ids_at`) calls this next, or every search that reads a row's last level
/// reports it damaged. Bytes it writes the checks over are trusted as they are. A segment without
/// read checks is left as it is. The bytes must be aligned to 8 (an error otherwise), as for
/// `from_bytes`.
pub fn reseal(bytes: &mut [u8]) -> io::Result<()> {
    if !checks_at(bytes) {
        return Ok(());
    }
    if bytes.as_ptr() as usize % 8 != 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "a segment is resealed in a buffer aligned to 8 bytes"));
    }
    let kind = Segment::parse(bytes, false)?.check_kind();
    check::seal(bytes, kind)
}

impl<'a> Segment<'a> {
    /// Reads a segment from bytes aligned to 8. Checks the header and that every array fits; reads
    /// nothing else. A segment with read checks (`MAGIC_07`, `MAGIC_09`, `MAGIC_10`) has its header and section
    /// table checked against their checksum here (once: what is read of them is kept), and every
    /// other unit when a search reads it (`Scratch::damage`).
    pub fn from_bytes(bytes: &'a [u8]) -> io::Result<Self> {
        Self::parse(bytes, true)
    }

    /// Whether the segment keeps read checks (`MAGIC_07`, `MAGIC_09`, `MAGIC_10`): its searches check what
    /// they read.
    pub fn checked(&self) -> bool {
        self.checks.is_some()
    }

    /// `from_bytes`; `verify` false skips the header's checksum (for `check::seal`, which writes it).
    pub(crate) fn parse(bytes: &'a [u8], verify: bool) -> io::Result<Self> {
        if bytes.len() < 8 * FIXED || bytes.as_ptr() as usize % 8 != 0 {
            return Err(bad("too short or not aligned to 8 bytes"));
        }
        // SAFETY: at least FIXED aligned words (checked above).
        let h = unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<u64>(), FIXED) };
        if !MAGICS.contains(&h[0]) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a calipers segment, or one from another format version"));
        }
        let (checked, laid) = (checked_magic(h[0]), build::Layout::of(h[0]));
        let (n, d, dp, lists, cd, nlevels) = (h[1] as usize, h[2] as usize, h[3] as usize, h[4] as usize, h[5] as usize, h[6] as usize);
        let metric = match h[7] {
            0 => Metric::L2,
            1 => Metric::Cosine,
            _ => return Err(bad("unknown metric")),
        };
        if nlevels == 0 || nlevels > MAX_LEVELS || dp % 16 != 0 || dp == 0 || cd > dp || cd == 0 || cd % 16 != 0 || lists == 0 {
            return Err(bad("inconsistent header"));
        }
        let sections = table_sections(h[0], nlevels);
        if bytes.len() < 8 * (FIXED + 2 * sections) {
            return Err(bad("truncated section table"));
        }
        // SAFETY: the table's words are inside the buffer (checked above) and aligned.
        let t = unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<u64>().add(FIXED), 2 * sections) };
        let (mean, basis, step) = (view::<f32>(bytes, t, 0)?, view::<f32>(bytes, t, 1)?, view::<f32>(bytes, t, 2)?);
        let cent = Level::dense(0, cd, 8, view(bytes, t, 3)?, view(bytes, t, 4)?);
        let (off, ids) = (view::<u64>(bytes, t, 5)?, view::<u64>(bytes, t, 6)?);
        let mut levels = Vec::with_capacity(nlevels);
        let mut lo: usize = 0;
        let mut shape = Vec::with_capacity(nlevels);
        for i in 0..nlevels {
            // (in a segment of the earlier format the word is the width alone: 8 bits)
            let (width, bits) = if h[0] == MAGIC_04 { (h[8 + i], 8) } else { (h[8 + i] & 0xffff_ffff, (h[8 + i] >> 32) as usize) };
            let hi = lo.checked_add(width as usize).ok_or_else(|| bad("a level's width"))?;
            if !(bits == 8 || (bits == 4 && i > 0 && (hi - lo) % 32 == 0)) || (hi - lo) % 16 != 0 || hi == lo {
                return Err(bad("a level's codes are neither int8 nor 4-bit pairs past the first level"));
            }
            shape.push((lo, hi, bits));
            lo = hi;
        }
        let mut records = None;
        if laid.records() {
            // A row's record: its numbers for every level, then its codes for every level. (Every
            // sum checked: a damaged header may say anything.)
            let widths = shape.iter().map(|&(lo, hi, bits)| (hi - lo).checked_mul(bits).map(|x| x / 8)).collect::<Option<Vec<usize>>>().ok_or_else(|| bad("a level's width"))?;
            let rec = widths.iter().try_fold(0usize, |a, &w| a.checked_add(16)?.checked_add(w)).and_then(|r| r.checked_next_multiple_of(16)).ok_or_else(|| bad("a record's length"))?;
            let region = t[2 * 8] as usize; // (level 0's numbers open the first record)
            let mut code_at = region.checked_add(16 * nlevels).ok_or_else(|| bad("the records' offset"))?;
            for (i, (&(lo, hi, bits), &w)) in shape.iter().zip(&widths).enumerate() {
                // (region + 16 i is below code_at, which did not overflow)
                if t[2 * (7 + 2 * i)] as usize != code_at || t[2 * (8 + 2 * i)] as usize != region + 16 * i || t[2 * (7 + 2 * i) + 1] as usize != n || t[2 * (8 + 2 * i) + 1] as usize != n {
                    return Err(bad("a level's place in the records"));
                }
                let level = Level { lo, hi, bits, codes: strided(bytes, t, 7 + 2 * i, rec, w)?, meta: strided(bytes, t, 8 + 2 * i, rec, 1)?, n, stride: rec, mstride: rec / 16 };
                code_at = code_at.checked_add(w).ok_or_else(|| bad("the records' offset"))?;
                levels.push(level);
            }
            if n.checked_mul(rec).and_then(|x| x.checked_add(region)).is_none_or(|end| end > bytes.len()) {
                return Err(bad("records out of bounds"));
            }
            records = Some(&bytes[region..region + n * rec]);
        } else {
            for (i, &(lo, hi, bits)) in shape.iter().enumerate() {
                let level = Level::dense(lo, hi, bits, view(bytes, t, 7 + 2 * i)?, view(bytes, t, 8 + 2 * i)?);
                if n.checked_mul(level.bytes()) != Some(level.codes.len()) || level.meta.len() != n {
                    return Err(bad("a level's arrays do not fit the row count"));
                }
                levels.push(level);
            }
        }
        let mut swept = levels.clone();
        if laid == build::Layout::FirstTwice {
            // The first level again, in sections of its own (after the sketches').
            let (at, l) = (laid.sections(nlevels) - 2, &levels[0]);
            let first = Level::dense(l.lo, l.hi, l.bits, view(bytes, t, at)?, view(bytes, t, at + 1)?);
            if n.checked_mul(first.bytes()) != Some(first.codes.len()) || first.meta.len() != n {
                return Err(bad("the first level's own sections do not fit the row count"));
            }
            swept[0] = first;
        }
        let n2 = h[18] as usize;
        let at = 7 + 2 * nlevels;
        let mut copies = Copies { levels: Vec::with_capacity(nlevels), off: view(bytes, t, at)?, ids: view(bytes, t, at + 1)?, src: view(bytes, t, at + 2)? };
        for (i, l) in levels.iter().enumerate() {
            let level = Level::dense(l.lo, l.hi, l.bits, view(bytes, t, at + 3 + 2 * i)?, view(bytes, t, at + 4 + 2 * i)?);
            if n2.checked_mul(l.bytes()) != Some(level.codes.len()) || level.meta.len() != n2 {
                return Err(bad("a level's copies do not fit their count"));
            }
            copies.levels.push(level);
        }
        if lists.checked_add(1) != Some(copies.off.len()) || copies.ids.len() != n2 || copies.src.len() != n2 || copies.off[0] != 0 || copies.off[lists] != n2 as u64 || copies.off.windows(2).any(|w| w[0] > w[1]) || copies.src.iter().any(|&r| r as usize >= n) {
            return Err(bad("the copies do not fit the header"));
        }
        let (sk, at) = (h[19] as usize, at + 3 + 2 * nlevels);
        // (the blocks start on an even address: each block's numbers, at an even offset in it, are read as u16;
        // the writer puts every section on 64 bytes)
        let s = Sketch { dims: sk, off: view(bytes, t, at)?, blocks: view(bytes, t, at + 1)?, units: std::array::from_fn(|i| f64::from_bits(h[20 + i]) as f32) };
        if sk > 0 && (sk % 16 != 0 || sk < cd || sk > dp || s.blocks.as_ptr() as usize % 2 != 0 || s.off.len() != lists + 1 || s.off[0] != 0 || off.len() != lists + 1 || (0..lists).any(|i| off[i] > off[i + 1] || s.off[i + 1] != s.off[i] + (off[i + 1] - off[i]).div_ceil(16)) || s.blocks.len() as u64 != s.off[lists] * s.block_bytes() as u64) {
            return Err(bad("the sketches do not fit the lists"));
        }
        let fits = lo == dp && mean.len() == d && basis.len() == dp * d && step.len() == dp && cent.codes.len() == lists * cd && cent.meta.len() == lists && off.len() == lists + 1 && ids.len() == n;
        if !fits || off[0] != 0 || off[lists] != n as u64 || off.windows(2).any(|w| w[0] > w[1]) {
            return Err(bad("arrays do not fit the header"));
        }
        let empty = (0..lists).filter(|&i| off[i] == off[i + 1] && copies.off[i] == copies.off[i + 1]).map(|i| i as u32).collect();
        let checks = if checked {
            let at = laid.sections(nlevels);
            let small: &[u64] = view(bytes, t, at)?;
            if small.len() != check::SMALL {
                return Err(bad("the checksums do not fit the header"));
            }
            if verify && check::crc(&[&bytes[..8 * (FIXED + 2 * sections)]]) as u64 != small[check::HEAD] {
                return Err(bad("the header and section table do not match their checksum"));
            }
            let stored = match small[check::KIND] {
                check::KIND_CRC => check::Stored::Crc { lists: view(bytes, t, at + 1)?, rows: view(bytes, t, at + 2)?, copies: view(bytes, t, at + 3)? },
                check::KIND_SUMS => check::Stored::Sums { lists: view(bytes, t, at + 1)?, rows: view(bytes, t, at + 2)?, copies: view(bytes, t, at + 3)? },
                k if check::KINDS_EARLIER.contains(&k) => return Err(bad(check::EARLIER)),
                _ => return Err(bad("the checksums are of a kind this reader does not know")),
            };
            let (l, r, c, list_bytes, unit_bytes) = match stored {
                check::Stored::Crc { lists, rows, copies } => (lists.len(), rows.len(), copies.len(), size_of::<[u32; 4]>(), size_of::<u32>()),
                check::Stored::Sums { lists, rows, copies } => (lists.len(), rows.len(), copies.len(), size_of::<[u64; 8]>(), size_of::<u64>()),
            };
            if l != lists || Some(r) != n.checked_mul(nlevels) || Some(c) != n2.checked_mul(nlevels) {
                return Err(bad("the checksums do not fit the header"));
            }
            // (each check section no longer than its room: not into the next one)
            check::in_rooms(t, bytes.len(), at, [8 * check::SMALL, list_bytes * l, unit_bytes * r, unit_bytes * c])?;
            Some(check::Checks { small, stored })
        } else {
            None
        };
        // The int16 copy of the basis, after the read checks' sections (`MAGIC_10`).
        let short = if h[0] == MAGIC_10 { Some(scan::ShortBasis::view(view::<u8>(bytes, t, sections - 1)?, dp, d)?) } else { None };
        Ok(Segment { n, d, cd, metric, kappa: f64::from_bits(h[16]), bmax: f64::from_bits(h[17]), levels, mean, basis, step, cent, off, ids, copies, sketch: (sk > 0).then_some(s), empty, half: std::sync::OnceLock::new(), short, lead: std::sync::OnceLock::new(), checks, trusted: std::sync::atomic::AtomicU32::new(0), trusted_short: std::sync::atomic::AtomicU32::new(0), swept, records })
    }

    /// Each level's codes and numbers as bytes, the first level first, in builds with the `pages`
    /// feature (for telling which rows a search read): where rows lie in records, the first level's
    /// own sections if the segment keeps them (`MAGIC_08`), then the records with no numbers beside
    /// them.
    #[cfg(feature = "pages")]
    pub fn level_bytes(&self) -> Vec<(&[u8], &[u8])> {
        let dense = |l: &Level<'a>| (crate::build::bytes_of(l.codes), crate::build::bytes_of(l.meta));
        match self.records() {
            Some(records) => self.swept.iter().take(1).filter(|l| l.dense_rows()).map(dense).chain([(records, &[][..])]).collect(),
            None => self.levels.iter().map(dense).collect(),
        }
    }

    /// The bytes a search reads a row at a time rather than list by list: every level's codes and
    /// numbers past the first (the rows' own and their copies'), and the ids. A host whose segment
    /// is a map of a file can tell the system that these are read at random (`MADV_RANDOM`): a page
    /// of them not in memory then costs one page read, not a read-ahead window of neighbours the
    /// search will not read, which would also push the lists' first levels out of memory. A search
    /// that asks for rows ahead (`Scratch::advise`) asks only for bytes of these and of
    /// `first_level_past_sketches`.
    ///
    /// Where a row's levels lie together in a record (segments with sketches), every row is read
    /// past its sketch, row by row: the records are all read at random. Where the segment keeps the
    /// first level in sections of its own too (`MAGIC_08`), those are read list by list only, and
    /// are not named; in the format before (`MAGIC_06`), a list read whole is read from the records
    /// and asked for as a range by a search that asks.
    pub fn read_by_row(&self) -> Vec<&[u8]> {
        let mut out = vec![crate::build::bytes_of(self.ids), crate::build::bytes_of(self.copies.ids)];
        if let Some(records) = self.records() {
            out.push(records);
        }
        let own = if self.records().is_some() { &[][..] } else { &self.levels[1.min(self.levels.len())..] };
        for l in own.iter().chain(self.copies.levels.iter().skip(1)) {
            out.push(crate::build::bytes_of(l.codes));
            out.push(crate::build::bytes_of(l.meta));
        }
        out
    }

    /// The rows' records, where a row's levels lie together (`MAGIC_06`, `MAGIC_08`): every row's
    /// numbers and codes, row after row.
    pub fn records(&self) -> Option<&'a [u8]> {
        self.records
    }

    /// Where the rows have sketches and a section a level, the rows' first level, its codes and its
    /// numbers (else nothing). A search of some lists that need not prove (a `Tail` share below 1)
    /// reads it only for the rows their sketches let through, a few a list (with 256 bits at
    /// Cohere's 10M rows), so a host whose segment is a map may treat it as read at random too while
    /// such searches ask for their rows ahead (`Scratch::advise`). A search that asks reads the
    /// lists it reads whole (before it has a bar, or every one when it proves) after asking for them
    /// as ranges. A search that proves reads it list by list, so a host that does not ask then
    /// should leave it to the system's read-ahead. (Nothing where rows lie in records: a row past
    /// its sketch is read from its record, which `read_by_row` names, and the first level's own
    /// sections of `MAGIC_08` are read list by list only.)
    pub fn first_level_past_sketches(&self) -> Vec<&[u8]> {
        match self.sketch {
            Some(_) if self.records().is_none() => vec![crate::build::bytes_of(self.levels[0].codes), crate::build::bytes_of(self.levels[0].meta)],
            _ => Vec::new(),
        }
    }

    /// Whether the segment keeps its rows' first level in sections of its own besides the records
    /// (`MAGIC_08`), which sweeps of whole lists read (`swept`).
    pub(crate) fn first_twice(&self) -> bool {
        self.swept[0].dense_rows() && !self.levels[0].dense_rows()
    }

    pub fn rows(&self) -> usize {
        self.n
    }
    pub fn dims(&self) -> usize {
        self.d
    }
    pub fn lists(&self) -> usize {
        self.off.len() - 1
    }
    /// How many levels a row's codes are split into, and how many coordinates they cover in all
    /// (the dimension rounded up to 16): the shape of what `encode` returns.
    pub fn shape(&self) -> (usize, usize) {
        (self.levels.len(), self.levels[self.levels.len() - 1].hi)
    }
    pub fn metric(&self) -> Metric {
        self.metric
    }
    /// Bytes of a row's sketch bits (`Encoded::sketch`); 0 if the segment keeps no sketches.
    pub fn sketch_bytes(&self) -> usize {
        self.sketch.as_ref().map_or(0, |s| s.dims / 8)
    }
    /// The rows' ids in the segment's row order (grouped by list): the order `search`'s `include`
    /// bits are in, and the order a host keeps its own per-row data in.
    pub fn ids(&self) -> &'a [u64] {
        self.ids
    }
    /// Where each list's rows are in the row order: those of list i at places off[i]..off[i + 1].
    /// A host can read the lists' lengths from it (as a measure of how many rows a search reads).
    pub fn off(&self) -> &[u64] {
        self.off
    }
    /// The largest |row - mean| among the segment's rows, rounded up. Every bound a search hands
    /// out owes something to the largest such length among the rows it reads (the segment's and
    /// those added), so a row added farther out than this can change what a search of other lists
    /// returns (`Scratch::lists_used`). A fold's segment keeps the largest of its segment's and
    /// the added rows' (`Model::bmax` is the least).
    pub fn bmax(&self) -> f64 {
        self.bmax
    }
    /// Rows in the longest list: what a `Scratch` is sized for.
    pub fn longest_list(&self) -> usize {
        self.off.windows(2).map(|w| (w[1] - w[0]) as usize).max().unwrap_or(0)
    }
}
