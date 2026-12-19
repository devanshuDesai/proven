//! A segment's model: everything of it but its rows' own sections (ids, codes, numbers, sketches).
//! That is the mean, the basis and its steps, the lists' centres, the rows per list, how the rows
//! are split into levels, the sketch's width and `kappa`. A row's codes, numbers and sketch are a
//! function of its vector and the model, so a host that keeps the model and the rows' ids (and can
//! give back each row's vector) can make the segment again, byte for byte (`Reencoder`), and encode
//! rows added later without the segment (`Model::encode`).
//!
//! The model's bytes (`Segment::write_model`) are a segment of no rows (every row section empty,
//! every list empty), so `Segment::from_bytes` checks them, its header saying all a segment's
//! header says (format, levels, metric), followed by a tail: a tag, the tail's version and length,
//! the rows, and the real offsets of the lists and of their sketch blocks. A later version may
//! add fields after these (`MODEL_VERSION`); a reader refuses a version it does not know.
//! Version 2 adds one: the kind of read checks the segment keeps (`CheckKind`: 1 CRCs, 2 sums),
//! which the reencoder makes again (a model keeps no checksums: one that says sums gets this
//! reader's sums, whatever sums its segment had). A model of a segment without read checks is
//! written as version 1, byte for byte as before; a version 1 model reads as one of no checks.
//! In version 2, bit 8 of that word (`KIND_SHORT`) says the segment keeps the basis's int16 copy
//! (`MAGIC_10`), which the reencoder makes again from the basis; readers before it refuse such a
//! model, as they refuse the segment.
//!
//! Making the rows again is the build's own second pass (`build::Coder`), not a copy of it.

use crate::build::{bytes_of, layout, Coder, Layout, Placed, Rows};
use crate::scan::Encoded;
use crate::{bad, CheckKind, Copies, Level, Metric, Segment, Sketch, FIXED, MAGIC};
use std::io;

/// Begins a model's tail.
const TAIL: u64 = u64::from_le_bytes(*b"PRVMODEL");
/// The latest version of the model's tail this kernel writes and reads (it writes version 1 for a
/// segment without read checks, and reads both).
pub const MODEL_VERSION: u64 = 2;
/// Words of a version 1 tail before the lists' offsets: tag, version, the tail's bytes, rows.
const TAIL_HEAD: usize = 4;
/// The bit of the kind's word that says the segment keeps the basis's int16 copy (`MAGIC_10`).
const KIND_SHORT: u64 = 1 << 8;

/// A segment's model, read from bytes (`Model::from_bytes`) or viewed in a segment (`Segment::model`).
pub struct Model<'a> {
    /// The segment as the model knows it: its rows' sections are empty, `n` and the offsets real.
    seg: Segment<'a>,
    off: Vec<u64>,
    sk_off: Vec<u64>,
    /// The segment's read checks, which the reencoder makes again.
    kind: CheckKind,
    /// Whether the segment keeps the basis's int16 copy (`MAGIC_10`), which the reencoder makes
    /// again.
    short: bool,
}

/// The kind's word in a version 2 tail.
fn kind_word(kind: CheckKind) -> u64 {
    match kind {
        CheckKind::None => 0,
        CheckKind::Crc => 1,
        CheckKind::Sums => 2,
    }
}

/// The words of a segment of no rows with `seg`'s model, and that segment's length.
fn empty_layout(seg: &Segment) -> (Vec<u64>, usize) {
    let levels: Vec<usize> = seg.levels.iter().map(|l| l.hi - l.lo).collect();
    let bits: Vec<usize> = seg.levels.iter().map(|l| l.bits).collect();
    let dp = levels.iter().sum::<usize>() as u64;
    let (mut words, len) = layout([MAGIC, 0, seg.d as u64, dp, seg.lists() as u64, seg.cd as u64, levels.len() as u64, seg.metric as u64], &levels, &bits, 0, 0, 0, Layout::Sections, CheckKind::None, false);
    let sk = seg.sketch.as_ref().map_or(0, |s| s.dims);
    let units = seg.sketch.as_ref().map_or([0f32; 4], |s| s.units);
    (words[16], words[17], words[18], words[19]) = (seg.kappa.to_bits(), seg.bmax.to_bits(), 0, sk as u64);
    (0..4).for_each(|i| words[20 + i] = (units[i] as f64).to_bits());
    (words, len)
}

impl<'a> Segment<'a> {
    /// Bytes of this segment's model (`write_model`).
    pub fn model_len(&self) -> usize {
        empty_layout(self).1 + tail_len(self.lists(), self.check_kind())
    }

    /// Writes this segment's model to `out` (`model_len` bytes, zeroed). An error for a segment
    /// with second copies of rows, which a model cannot make again.
    pub fn write_model(&self, out: &mut [u8]) -> io::Result<()> {
        if !self.copies.ids.is_empty() {
            return Err(bad("a segment with second copies has no model"));
        }
        let (words, len) = empty_layout(self);
        let lists = self.lists();
        let start = |section: usize| words[FIXED + 2 * section] as usize;
        let small: [&[u8]; 5] = [bytes_of(self.mean), bytes_of(self.basis), bytes_of(self.step), bytes_of(self.cent.codes), bytes_of(self.cent.meta)];
        for (i, b) in small.iter().enumerate() {
            out[start(i)..][..b.len()].copy_from_slice(b);
        }
        // (the lists' offsets, the copies' and the sketches' are all zeros in a segment of no rows)
        out[..8 * words.len()].copy_from_slice(bytes_of(&words));
        let sk_off: Vec<u64> = self.sketch.as_ref().map_or(vec![0u64; lists + 1], |s| s.off.to_vec());
        let kind = self.check_kind();
        let tail_len = tail_len(lists, kind);
        let version = if kind == CheckKind::None { 1 } else { 2 };
        let short = if self.short.is_some() { KIND_SHORT } else { 0 };
        let tail = &mut out[len..];
        for (i, w) in [TAIL, version, tail_len as u64, self.n as u64].into_iter().enumerate() {
            tail[8 * i..][..8].copy_from_slice(&w.to_ne_bytes());
        }
        let at = 8 * TAIL_HEAD;
        tail[at..][..8 * (lists + 1)].copy_from_slice(bytes_of(self.off));
        tail[at + 8 * (lists + 1)..][..8 * (lists + 1)].copy_from_slice(bytes_of(&sk_off));
        if version == 2 {
            tail[at + 16 * (lists + 1)..][..8].copy_from_slice(&(kind_word(kind) | short).to_ne_bytes());
        }
        Ok(())
    }

    /// This segment's model, viewed in its bytes.
    pub fn model(&self) -> Model<'a> {
        let sk_off: Vec<u64> = self.sketch.as_ref().map_or(vec![0u64; self.lists() + 1], |s| s.off.to_vec());
        Model { seg: hollow(self, self.n, &[], self.off), off: self.off.to_vec(), sk_off, kind: self.check_kind(), short: self.short.is_some() }
    }

    /// This segment made again from its rows' vectors (row p, in `ids()` order, is `input.row(p)`):
    /// byte for byte what the build wrote, if the vectors and the arithmetic are the build's.
    pub fn reencode_to<R: Rows + ?Sized, B: AsMut<[u8]>>(&self, input: &R, make: impl FnOnce(usize) -> io::Result<B>) -> io::Result<B> {
        self.model().reencode_to(self.ids, input, make)
    }

    /// Bytes of this segment's model (as `model_len`).
    pub fn model_bytes(&self) -> usize {
        self.model_len()
    }

    /// The byte ranges of the per-row sections (ids, each level's codes and numbers, sketches), by
    /// name: where rows lie in records, the records as one range, and in `MAGIC_08` the first
    /// level's own codes and numbers.
    pub fn row_sections(bytes: &[u8]) -> Vec<(String, usize, usize)> {
        let h = |i: usize| u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap()) as usize;
        let (n, nl, laid) = (h(1), h(6), Layout::of(h(0) as u64));
        let t = |s: usize| (h(FIXED + 2 * s), h(FIXED + 2 * s + 1));
        let mut out = Vec::new();
        let (off, len) = t(6);
        out.push(("ids".into(), off, 8 * len));
        if laid.records() {
            // (level 0's numbers open the first record; a level's word is its width and its bits)
            let rec = crate::record_bytes((0..nl).map(|i| (h(8 + i) & 0xffff_ffff) * (h(8 + i) >> 32) / 8));
            out.push(("records".into(), t(8).0, n * rec));
            if laid == Layout::FirstTwice {
                let at = laid.sections(nl) - 2;
                out.push(("codes0".into(), t(at).0, t(at).1));
                out.push(("numbers0".into(), t(at + 1).0, 16 * t(at + 1).1));
            }
        } else {
            for i in 0..nl {
                let (o, l) = t(7 + 2 * i);
                out.push((format!("codes{i}"), o, l));
                let (o, l) = t(8 + 2 * i);
                out.push((format!("numbers{i}"), o, 16 * l));
            }
        }
        let (o, l) = t(10 + 4 * nl + 1);
        out.push(("sketches".into(), o, l));
        out
    }
}

/// How the segment a model makes again lays its rows out (`sk` bits of sketch a row): as a build
/// does, in records with the first level again in sections of its own where there are sketches,
/// whatever layout the segment the model was written from had (a model does not say).
fn laid(sk: usize) -> Layout {
    if sk > 0 { Layout::FirstTwice } else { Layout::Sections }
}

/// Bytes of a model's tail: its head, the lists' and sketch blocks' offsets, and in version 2 the
/// kind of read checks (version 1, without it, where there are none).
fn tail_len(lists: usize, kind: CheckKind) -> usize {
    8 * TAIL_HEAD + 16 * (lists + 1) + if kind == CheckKind::None { 0 } else { 8 }
}

/// `seg`'s model as a segment of `n` rows whose row sections are empty, its lists' offsets `off`.
fn hollow<'a>(seg: &Segment<'a>, n: usize, sk_off: &'a [u64], off: &'a [u64]) -> Segment<'a> {
    let level = |l: &Level<'a>| Level::dense(l.lo, l.hi, l.bits, &[], &[]);
    Segment {
        n,
        d: seg.d,
        cd: seg.cd,
        metric: seg.metric,
        kappa: seg.kappa,
        bmax: seg.bmax,
        levels: seg.levels.iter().map(level).collect(),
        swept: seg.levels.iter().map(level).collect(),
        mean: seg.mean,
        basis: seg.basis,
        step: seg.step,
        cent: Level::dense(seg.cent.lo, seg.cent.hi, seg.cent.bits, seg.cent.codes, seg.cent.meta),
        off,
        ids: &[],
        copies: Copies { levels: Vec::new(), off: seg.copies.off, ids: &[], src: &[] },
        sketch: seg.sketch.as_ref().map(|s| Sketch { dims: s.dims, off: if sk_off.is_empty() { s.off } else { sk_off }, blocks: &[], units: s.units }),
        empty: Vec::new(),
        half: std::sync::OnceLock::new(),
        short: None,
        lead: std::sync::OnceLock::new(),
        checks: None,
        trusted: std::sync::atomic::AtomicU32::new(0),
        trusted_short: std::sync::atomic::AtomicU32::new(0),
        records: None,
    }
}

impl<'a> Model<'a> {
    /// Reads a model from bytes aligned to 8 (as `Segment::write_model` wrote them).
    pub fn from_bytes(bytes: &'a [u8]) -> io::Result<Model<'a>> {
        let empty = Segment::from_bytes(bytes)?;
        if empty.n != 0 || !empty.copies.ids.is_empty() {
            return Err(bad("not a model"));
        }
        let (_, len) = empty_layout(&empty);
        let lists = empty.lists();
        let head = bytes.get(len..len + 8 * TAIL_HEAD).ok_or_else(|| bad("a model's tail is missing"))?;
        let head_word = |i: usize| u64::from_ne_bytes(head[8 * i..8 * i + 8].try_into().unwrap());
        if head_word(0) != TAIL {
            return Err(bad("a model's tail is damaged"));
        }
        let version = head_word(1);
        if version != 1 && version != 2 {
            return Err(bad(&format!("a model of version {version} (this kernel reads versions 1 to {MODEL_VERSION})")));
        }
        let fields = 8 * TAIL_HEAD + 16 * (lists + 1) + if version == 2 { 8 } else { 0 };
        let tail = bytes.get(len..len.saturating_add(head_word(2) as usize)).filter(|t| t.len() >= fields).ok_or_else(|| bad("a model's tail is cut short"))?;
        let word = |i: usize| u64::from_ne_bytes(tail[8 * i..8 * i + 8].try_into().unwrap());
        let n = word(3) as usize;
        let kind_word = (version == 2).then(|| word(TAIL_HEAD + 2 * (lists + 1)));
        let short = kind_word.is_some_and(|w| w & KIND_SHORT != 0);
        let kind = match kind_word.map(|w| w & !KIND_SHORT) {
            None | Some(0) => CheckKind::None,
            Some(1) => CheckKind::Crc,
            Some(2) => CheckKind::Sums,
            Some(_) => return Err(bad("a model's kind of read checks is unknown")),
        };
        if short && kind == CheckKind::None {
            return Err(bad("a model's int16 basis without read checks"));
        }
        let off: Vec<u64> = (0..=lists).map(|i| word(TAIL_HEAD + i)).collect();
        let sk_off: Vec<u64> = (0..=lists).map(|i| word(TAIL_HEAD + 1 + lists + i)).collect();
        let sk = empty.sketch.as_ref().map_or(0, |s| s.dims);
        if off[0] != 0 || off[lists] != n as u64 || off.windows(2).any(|w| w[0] > w[1]) || (sk > 0 && (sk_off[0] != 0 || (0..lists).any(|i| sk_off[i + 1] != sk_off[i] + (off[i + 1] - off[i]).div_ceil(16)))) {
            return Err(bad("a model's lists do not fit its rows"));
        }
        // (the offsets are owned by the model: the segment's views of them are filled in below)
        let mut model = Model { seg: hollow(&empty, n, &[], empty.off), off, sk_off, kind, short };
        // SAFETY: the vectors live as long as the model and are never changed or moved (a Vec's
        // buffer stays where it is when the Vec is moved); the views are dropped with it.
        unsafe {
            model.seg.off = std::slice::from_raw_parts(model.off.as_ptr(), model.off.len());
            if let Some(s) = model.seg.sketch.as_mut() {
                s.off = std::slice::from_raw_parts(model.sk_off.as_ptr(), model.sk_off.len());
            }
        }
        Ok(model)
    }

    /// Rows of the segment the model is of.
    pub fn rows(&self) -> usize {
        self.seg.n
    }
    /// The read checks of the segment the model is of, which `reencoder` makes again.
    pub fn check_kind(&self) -> CheckKind {
        self.kind
    }
    pub fn dims(&self) -> usize {
        self.seg.d
    }
    pub fn lists(&self) -> usize {
        self.seg.lists()
    }
    /// The built segment's `Segment::bmax`. A fold's segment keeps the largest of its segment's and
    /// the added rows', so every segment folded from the built one has one at least this large: a
    /// row added no farther out changes no search's (`Scratch::lists_used`).
    pub fn bmax(&self) -> f64 {
        self.seg.bmax
    }
    pub fn metric(&self) -> Metric {
        self.seg.metric
    }
    /// As `Segment::shape`.
    pub fn shape(&self) -> (usize, usize) {
        self.seg.shape()
    }
    /// As `Segment::sketch_bytes`.
    pub fn sketch_bytes(&self) -> usize {
        self.seg.sketch_bytes()
    }
    /// The rows of each list: rows of list i are at places off[i]..off[i + 1].
    pub fn off(&self) -> &[u64] {
        &self.off
    }

    /// Encodes a row as `Segment::encode` does with the segment this is the model of, byte for byte.
    /// A model's bytes keep no read checks: nothing is checked.
    pub fn encode(&self, vector: &[f32]) -> Option<Encoded> {
        self.seg.encode(vector)
    }

    /// As `Segment::encode_many`.
    pub fn encode_many(&self, vectors: &[&[f32]]) -> Vec<Option<Encoded>> {
        self.seg.encode_many(vectors)
    }

    /// Bytes of the segment `reencoder` makes.
    pub fn segment_len(&self) -> usize {
        let levels: Vec<usize> = self.seg.levels.iter().map(|l| l.hi - l.lo).collect();
        let bits: Vec<usize> = self.seg.levels.iter().map(|l| l.bits).collect();
        let sk = self.seg.sketch.as_ref().map_or(0, |s| s.dims);
        layout(self.head(), &levels, &bits, self.seg.n, 0, self.sk_off[self.lists()] as usize * (2 * sk + 128), laid(sk), self.kind, self.short).1
    }

    fn head(&self) -> [u64; 8] {
        let dp: usize = self.seg.levels.iter().map(|l| l.hi - l.lo).sum();
        [MAGIC, self.seg.n as u64, self.seg.d as u64, dp as u64, self.lists() as u64, self.seg.cd as u64, self.seg.levels.len() as u64, self.seg.metric as u64]
    }

    /// Makes the segment again in `out` (zeroed, at least `segment_len` bytes, aligned to 8 where it
    /// keeps read checks, `check_kind`, else `finish` is an error), its rows named
    /// `ids` (in place order): rows are given to `Reencoder::add` in any order and groups, then
    /// `finish` writes what depends on all of them. A row never given is written as zeros: the
    /// segment is then sound only once a fold leaves it out (`Reencoder::present`).
    pub fn reencoder<'m>(&'m self, ids: &'m [u64], out: &'m mut [u8]) -> io::Result<Reencoder<'m>> {
        let (n, lists, seg) = (self.seg.n, self.lists(), &self.seg);
        if ids.len() != n || out.len() < self.segment_len() {
            return Err(bad("the rows or the buffer do not fit the model"));
        }
        let levels: Vec<usize> = seg.levels.iter().map(|l| l.hi - l.lo).collect();
        let bits: Vec<usize> = seg.levels.iter().map(|l| l.bits).collect();
        let nl = levels.len();
        let sk = seg.sketch.as_ref().map_or(0, |s| s.dims);
        let (words, len) = layout(self.head(), &levels, &bits, n, 0, self.sk_off[lists] as usize * (2 * sk + 128), laid(sk), self.kind, self.short);
        // (the int16 copy made again from the basis, as the build made it: the same arithmetic)
        let short = match crate::build::short_at(&words) {
            Some(at) => Some((at, crate::scan::ShortMade::of(seg.basis, seg.d).ok_or_else(|| bad("the basis's int16 copy could not be made again"))?.section())),
            None => None,
        };
        let start = |section: usize| words[FIXED + 2 * section] as usize;
        let out = &mut out[..len];
        let small: [&[u8]; 6] = [bytes_of(seg.mean), bytes_of(seg.basis), bytes_of(seg.step), bytes_of(seg.cent.codes), bytes_of(seg.cent.meta), bytes_of(&self.off)];
        for (i, b) in small.iter().enumerate() {
            out[start(i)..][..b.len()].copy_from_slice(b);
        }
        if let Some((at, b)) = &short {
            out[*at..][..b.len()].copy_from_slice(b);
        }
        let (copies_at, sketch_at) = (7 + 2 * nl, 10 + 4 * nl);
        out[start(copies_at)..][..8 * (lists + 1)].fill(0);
        out[start(sketch_at)..][..8 * (lists + 1)].copy_from_slice(bytes_of(&self.sk_off));
        let mut list_of = vec![0u32; n];
        (0..lists).for_each(|l| list_of[self.off[l] as usize..self.off[l + 1] as usize].fill(l as u32));
        let cd = seg.cd;
        let decoded = seg.cent.codes.iter().enumerate().map(|(i, &c)| c as f32 * seg.step[i % cd]).collect();
        let basis64 = seg.basis.iter().map(|&v| v as f64).collect();
        let mut coder = Coder::new(words, seg.metric, seg.kappa, seg.mean, basis64, seg.step, levels, bits, decoded, seg.cent.meta, &self.off, &self.sk_off, sk, None);
        // The built segment's bmax, at least, whatever rows are given: every segment of the model
        // keeps one as large (`Model::bmax`). Given every row, it is what the build found.
        coder.bmax = seg.bmax;
        Ok(Reencoder { coder, out, ids, list_of, present: vec![0u64; n.div_ceil(64)], kind: self.kind })
    }

    /// The whole segment again, row p (in place order) encoded from `input.row(p)`, named `ids[p]`.
    pub fn reencode_to<R: Rows + ?Sized, B: AsMut<[u8]>>(&self, ids: &[u64], input: &R, make: impl FnOnce(usize) -> io::Result<B>) -> io::Result<B> {
        assert!(input.len() == self.seg.n && input.dim() == self.seg.d, "the segment's rows");
        let mut made = make(self.segment_len())?;
        let mut r = self.reencoder(ids, made.as_mut())?;
        let places: Vec<u32> = (0..self.seg.n as u32).collect();
        r.add(&places, input)?;
        r.finish()?;
        Ok(made)
    }
}

/// A segment being made again from its model (`Model::reencoder`), by the build's second pass.
pub struct Reencoder<'m> {
    coder: Coder<'m>,
    out: &'m mut [u8],
    ids: &'m [u64],
    list_of: Vec<u32>,
    present: Vec<u64>,
    kind: CheckKind,
}

impl Reencoder<'_> {
    /// Rotates rows by a plain loop in f64 instead of the build's GEMM: another order of summation,
    /// as another CPU's GEMM may use (a test of what that changes).
    pub fn set_plain_rotation(&mut self, plain: bool) {
        self.coder.plain = plain;
    }

    /// A bit per place: the rows given so far.
    pub fn present(&self) -> &[u64] {
        &self.present
    }

    /// Encodes `input`'s rows, row i into place `places[i]` (each under the list it is under in
    /// the model), as the build's second pass encodes them. An error if a row is not finite.
    pub fn add<R: Rows + ?Sized>(&mut self, places: &[u32], input: &R) -> io::Result<()> {
        assert!(input.len() == places.len() && input.dim() == self.coder_dims(), "a row per place");
        let (list_of, ids) = (&self.list_of, self.ids);
        let at = |r: usize| {
            let p = places[r] as usize;
            Placed { place: p, list: list_of[p] as usize, id: ids[p], copy: None }
        };
        self.coder.add(input, 0..places.len(), at, self.out)?;
        places.iter().for_each(|&p| self.present[p as usize / 64] |= 1 << (p % 64));
        Ok(())
    }

    fn coder_dims(&self) -> usize {
        self.coder.dims()
    }

    /// Writes what depends on every row (the sketches' units and numbers, the largest distance
    /// from the mean) and the header, and the read checks of the model's kind (`Model::check_kind`),
    /// for which the buffer must be aligned to 8 bytes (an error otherwise). Rows never given
    /// count for nothing.
    pub fn finish(self) -> io::Result<()> {
        self.coder.finish(0, self.out)?;
        if crate::checks_at(self.out) {
            crate::check::seal(self.out, self.kind)?;
        }
        Ok(())
    }
}
