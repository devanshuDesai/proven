//! A segment's model: everything of it but its rows' own sections (ids, codes, numbers, sketches).
//! That is the mean, the basis and its steps, the lists' centres, the rows per list, how the rows
//! are split into levels, the sketch's width and `kappa`. A row's codes, numbers and sketch are a
//! function of its vector and the model, so a host that keeps the model and the rows' ids (and can
//! give back each row's vector) can make the segment again, byte for byte (`Reencoder`), and encode
//! rows added later without the segment (`Model::encode`).
//!
//! The model's bytes (`Segment::write_model`) are a segment of no rows (every row section empty,
//! every list empty), so `Segment::from_bytes` checks them, followed by a tail: a tag, the rows,
//! and the real offsets of the lists and of their sketch blocks.

use crate::build::{block, bytes_of, encode, layout, sketch, times_transposed_f64, Rows, BLOCK};
use crate::scan::Encoded;
use crate::{bad, Copies, Level, Metric, Segment, Sketch, FIXED, MAGIC};
use rayon::prelude::*;
use std::io;

/// Begins a model's tail.
const TAIL: u64 = u64::from_le_bytes(*b"PRVMODL1");

/// A segment's model, read from bytes (`Model::from_bytes`) or viewed in a segment (`Segment::model`).
pub struct Model<'a> {
    /// The segment as the model knows it: its rows' sections are empty, `n` and the offsets real.
    seg: Segment<'a>,
    off: Vec<u64>,
    sk_off: Vec<u64>,
}

/// The words of a segment of no rows with `seg`'s model, and that segment's length.
fn empty_layout(seg: &Segment) -> (Vec<u64>, usize) {
    let levels: Vec<usize> = seg.levels.iter().map(|l| l.hi - l.lo).collect();
    let dp = levels.iter().sum::<usize>() as u64;
    let (mut words, len) = layout([MAGIC, 0, seg.d as u64, dp, seg.lists() as u64, seg.cd as u64, levels.len() as u64, seg.metric as u64], &levels, 0, 0, 0);
    let sk = seg.sketch.as_ref().map_or(0, |s| s.dims);
    let units = seg.sketch.as_ref().map_or([0f32; 4], |s| s.units);
    (words[16], words[17], words[18], words[19]) = (seg.kappa.to_bits(), seg.bmax.to_bits(), 0, sk as u64);
    (0..4).for_each(|i| words[20 + i] = (units[i] as f64).to_bits());
    (words, len)
}

impl<'a> Segment<'a> {
    /// Bytes of this segment's model (`write_model`).
    pub fn model_len(&self) -> usize {
        empty_layout(self).1 + 16 + 16 * (self.lists() + 1)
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
        let tail = &mut out[len..];
        tail[..8].copy_from_slice(&TAIL.to_ne_bytes());
        tail[8..16].copy_from_slice(&(self.n as u64).to_ne_bytes());
        tail[16..][..8 * (lists + 1)].copy_from_slice(bytes_of(self.off));
        tail[16 + 8 * (lists + 1)..][..8 * (lists + 1)].copy_from_slice(bytes_of(&sk_off));
        Ok(())
    }

    /// This segment's model, viewed in its bytes.
    pub fn model(&self) -> Model<'a> {
        let sk_off: Vec<u64> = self.sketch.as_ref().map_or(vec![0u64; self.lists() + 1], |s| s.off.to_vec());
        Model { seg: hollow(self, self.n, &[], self.off), off: self.off.to_vec(), sk_off }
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

    /// The byte ranges of the per-row sections (ids, each level's codes and numbers, sketches), by name.
    pub fn row_sections(bytes: &[u8]) -> Vec<(String, usize, usize)> {
        let h = |i: usize| u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap()) as usize;
        let nl = h(6);
        let t = |s: usize| (h(FIXED + 2 * s), h(FIXED + 2 * s + 1));
        let mut out = Vec::new();
        let (off, len) = t(6);
        out.push(("ids".into(), off, 8 * len));
        for i in 0..nl {
            let (o, l) = t(7 + 2 * i);
            out.push((format!("codes{i}"), o, l));
            let (o, l) = t(8 + 2 * i);
            out.push((format!("numbers{i}"), o, 16 * l));
        }
        let (o, l) = t(10 + 4 * nl + 1);
        out.push(("sketches".into(), o, l));
        out
    }
}

/// `seg`'s model as a segment of `n` rows whose row sections are empty, its lists' offsets `off`.
fn hollow<'a>(seg: &Segment<'a>, n: usize, sk_off: &'a [u64], off: &'a [u64]) -> Segment<'a> {
    let level = |l: &Level<'a>| Level { lo: l.lo, hi: l.hi, codes: &[], meta: &[] };
    Segment {
        n,
        d: seg.d,
        cd: seg.cd,
        metric: seg.metric,
        kappa: seg.kappa,
        bmax: seg.bmax,
        levels: seg.levels.iter().map(level).collect(),
        mean: seg.mean,
        basis: seg.basis,
        step: seg.step,
        cent: Level { lo: seg.cent.lo, hi: seg.cent.hi, codes: seg.cent.codes, meta: seg.cent.meta },
        off,
        ids: &[],
        copies: Copies { levels: Vec::new(), off: seg.copies.off, ids: &[], src: &[] },
        sketch: seg.sketch.as_ref().map(|s| Sketch { dims: s.dims, off: if sk_off.is_empty() { s.off } else { sk_off }, blocks: &[], units: s.units }),
        empty: Vec::new(),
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
        let tail = bytes.get(len..len + 16 + 16 * (lists + 1)).ok_or_else(|| bad("a model's tail is missing"))?;
        let word = |i: usize| u64::from_ne_bytes(tail[8 * i..8 * i + 8].try_into().unwrap());
        if word(0) != TAIL {
            return Err(bad("a model's tail is damaged"));
        }
        let n = word(1) as usize;
        let off: Vec<u64> = (0..=lists).map(|i| word(2 + i)).collect();
        let sk_off: Vec<u64> = (0..=lists).map(|i| word(3 + lists + i)).collect();
        let sk = empty.sketch.as_ref().map_or(0, |s| s.dims);
        if off[0] != 0 || off[lists] != n as u64 || off.windows(2).any(|w| w[0] > w[1]) || (sk > 0 && (sk_off[0] != 0 || (0..lists).any(|i| sk_off[i + 1] != sk_off[i] + (off[i + 1] - off[i]).div_ceil(16)))) {
            return Err(bad("a model's lists do not fit its rows"));
        }
        // (the offsets are owned by the model: the segment's views of them are filled in below)
        let mut model = Model { seg: hollow(&empty, n, &[], empty.off), off, sk_off };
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
    pub fn dims(&self) -> usize {
        self.seg.d
    }
    pub fn lists(&self) -> usize {
        self.seg.lists()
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
    pub fn encode(&self, vector: &[f32]) -> Option<Encoded> {
        self.seg.encode(vector)
    }

    /// Bytes of the segment `reencoder` makes.
    pub fn segment_len(&self) -> usize {
        let levels: Vec<usize> = self.seg.levels.iter().map(|l| l.hi - l.lo).collect();
        let sk = self.seg.sketch.as_ref().map_or(0, |s| s.dims);
        layout(self.head(), &levels, self.seg.n, 0, self.sk_off[self.lists()] as usize * (2 * sk + 128)).1
    }

    fn head(&self) -> [u64; 8] {
        let dp: usize = self.seg.levels.iter().map(|l| l.hi - l.lo).sum();
        [MAGIC, self.seg.n as u64, self.seg.d as u64, dp as u64, self.lists() as u64, self.seg.cd as u64, self.seg.levels.len() as u64, self.seg.metric as u64]
    }

    /// Makes the segment again in `out` (zeroed, at least `segment_len` bytes), its rows named
    /// `ids` (in place order): rows are given to `Reencoder::add` in any order and groups, then
    /// `finish` writes what depends on all of them. A row never given is written as zeros: the
    /// segment is then sound only once a fold leaves it out (`Reencoder::present`).
    pub fn reencoder<'m>(&'m self, ids: &'m [u64], out: &'m mut [u8]) -> io::Result<Reencoder<'m, 'a>> {
        let (n, lists) = (self.seg.n, self.lists());
        if ids.len() != n || out.len() < self.segment_len() {
            return Err(bad("the rows or the buffer do not fit the model"));
        }
        let levels: Vec<usize> = self.seg.levels.iter().map(|l| l.hi - l.lo).collect();
        let (nl, dp) = (levels.len(), levels.iter().sum::<usize>());
        let sk = self.seg.sketch.as_ref().map_or(0, |s| s.dims);
        let (words, len) = layout(self.head(), &levels, n, 0, self.sk_off[lists] as usize * (2 * sk + 128));
        let start = |section: usize| words[FIXED + 2 * section] as usize;
        let out = &mut out[..len];
        let small: [&[u8]; 6] = [bytes_of(self.seg.mean), bytes_of(self.seg.basis), bytes_of(self.seg.step), bytes_of(self.seg.cent.codes), bytes_of(self.seg.cent.meta), bytes_of(&self.off)];
        for (i, b) in small.iter().enumerate() {
            out[start(i)..][..b.len()].copy_from_slice(b);
        }
        let (copies_at, sketch_at) = (7 + 2 * nl, 10 + 4 * nl);
        out[start(copies_at)..][..8 * (lists + 1)].fill(0);
        out[start(sketch_at)..][..8 * (lists + 1)].copy_from_slice(bytes_of(&self.sk_off));
        out[start(6)..][..8 * n].copy_from_slice(bytes_of(ids));
        let mut list_of = vec![0u32; n];
        (0..lists).for_each(|l| list_of[self.off[l] as usize..self.off[l + 1] as usize].fill(l as u32));
        let cd = self.seg.cd;
        Ok(Reencoder {
            model: self,
            out,
            words,
            levels,
            nl,
            dp,
            sk,
            basis64: self.seg.basis.iter().map(|&v| v as f64).collect(),
            decoded: self.seg.cent.codes.iter().enumerate().map(|(i, &c)| c as f32 * self.seg.step[i % cd]).collect(),
            list_of,
            sk_numbers: vec![[0f32; 4]; if sk > 0 { n } else { 0 }],
            bmax: 0.0,
            present: vec![0u64; n.div_ceil(64)],
            plain: false,
        })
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

/// A segment being made again from its model (`Model::reencoder`).
pub struct Reencoder<'m, 'a> {
    model: &'m Model<'a>,
    out: &'m mut [u8],
    words: Vec<u64>,
    levels: Vec<usize>,
    nl: usize,
    dp: usize,
    sk: usize,
    basis64: Vec<f64>,
    decoded: Vec<f32>,
    list_of: Vec<u32>,
    sk_numbers: Vec<[f32; 4]>, // by place, until their largest are known
    bmax: f64,
    present: Vec<u64>,
    plain: bool,
}

impl Reencoder<'_, '_> {
    /// Rotates rows by a plain loop in f64 instead of the build's GEMM: another order of summation,
    /// as another CPU's GEMM may use (a test of what that changes).
    pub fn set_plain_rotation(&mut self, plain: bool) {
        self.plain = plain;
    }

    /// A bit per place: the rows given so far.
    pub fn present(&self) -> &[u64] {
        &self.present
    }

    /// Encodes `input`'s rows, row i into place `places[i]` (each under the list it is under in
    /// the model), as the build's second pass encodes them. An error if a row is not finite.
    pub fn add<R: Rows + ?Sized>(&mut self, places: &[u32], input: &R) -> io::Result<()> {
        let seg = &self.model.seg;
        let (d, dp, nl, sk, cd) = (seg.d, self.dp, self.nl, self.sk, seg.cd);
        assert!(input.len() == places.len() && input.dim() == d, "a row per place");
        let start = |section: usize| self.words[FIXED + 2 * section] as usize;
        let (blocks_at, sk_block) = (start(10 + 4 * nl + 1), 2 * sk + 128);
        let (mut buf, mut v, mut rot) = (Vec::with_capacity(BLOCK * d), vec![0f32; d], vec![0f64; BLOCK * dp]);
        let (mut row_codes, mut row_numbers) = (vec![0i8; BLOCK * dp], vec![0f32; BLOCK * (3 * nl + 1)]);
        let (mut row_bits, mut row_sketch) = (vec![0u8; BLOCK * (sk / 8)], vec![[0f32; 4]; BLOCK]);
        for s in (0..places.len()).step_by(BLOCK) {
            let rows = s..(s + BLOCK).min(places.len());
            block(input, rows.clone(), seg.metric, Some(seg.mean), &mut v, &mut buf)?;
            let norms: Vec<f64> = buf.chunks_exact(d).map(|a| a.iter().map(|v| v * v).sum()).collect();
            self.bmax = norms.iter().fold(self.bmax, |m, n2| m.max(n2.sqrt()));
            let y = &mut rot[..rows.len() * dp];
            if self.plain {
                for (yr, xr) in y.chunks_exact_mut(dp).zip(buf.chunks_exact(d)) {
                    for (k, out) in yr.iter_mut().enumerate() {
                        *out = xr.iter().zip(&self.basis64[k * d..][..d]).fold(0.0, |a, (x, b)| a + x * b);
                    }
                }
            } else {
                times_transposed_f64(&buf, &self.basis64, d, y);
            }
            let (kappa, levels) = (seg.kappa, &self.levels);
            (y.par_chunks_exact(dp), &norms, row_codes.par_chunks_exact_mut(dp), row_numbers.par_chunks_exact_mut(3 * nl + 1)).into_par_iter().for_each(|(y, &n2, c, m)| encode(y, n2, kappa, 0.0, seg.step, levels, c, m));
            if sk > 0 {
                let (list_of, decoded, cent) = (&self.list_of, &self.decoded, &seg.cent);
                (y.par_chunks_exact(dp), &norms, &places[rows.clone()], row_bits.par_chunks_exact_mut(sk / 8), &mut row_sketch[..rows.len()]).into_par_iter().for_each(|(y, &n2, &p, bits, numbers)| {
                    let l = list_of[p as usize] as usize;
                    *numbers = sketch(y, n2, kappa, &decoded[l * cd..][..cd], cent.meta[l][3], sk, bits);
                });
            }
            for (i, r) in rows.enumerate() {
                let p = places[r] as usize;
                self.present[p / 64] |= 1 << (p % 64);
                let (c, m) = (&row_codes[i * dp..][..dp], &row_numbers[i * (3 * nl + 1)..][..3 * nl + 1]);
                if sk > 0 {
                    let l = self.list_of[p] as usize;
                    let at = p - self.model.off[l] as usize;
                    let blk = blocks_at + (self.model.sk_off[l] as usize + at / 16) * sk_block;
                    (0..sk / 8).for_each(|b| self.out[blk + 16 * b + at % 16] = row_bits[i * (sk / 8) + b]);
                    self.sk_numbers[p] = row_sketch[i];
                }
                let mut lo = 0;
                for (li, &w) in self.levels.iter().enumerate() {
                    let numbers = [m[3 * li], m[3 * li + 1], m[3 * li + 2], m[3 * nl]];
                    self.out[start(7 + 2 * li) + p * w..][..w].copy_from_slice(bytes_of(&c[lo..lo + w]));
                    self.out[start(8 + 2 * li) + 16 * p..][..16].copy_from_slice(bytes_of(&numbers));
                    lo += w;
                }
            }
        }
        Ok(())
    }

    /// Writes what depends on every row (the sketches' units and numbers, the largest distance
    /// from the mean) and the header. Rows never given count for nothing.
    pub fn finish(mut self) -> io::Result<()> {
        let model = self.model;
        let (sk, lists, nl) = (self.sk, model.lists(), self.nl);
        if sk > 0 {
            let blocks_at = self.words[FIXED + 2 * (10 + 4 * nl + 1)] as usize;
            let top = |i: usize| self.sk_numbers.iter().fold(0f32, |m, v| m.max(v[i].abs())).max(f32::MIN_POSITIVE) as f64;
            let units = [top(0) / 65535.0, top(1) / 32767.0, top(2) / 65535.0, top(3) / 65535.0];
            for l in 0..lists {
                let len = (model.off[l + 1] - model.off[l]) as usize;
                for at in 0..len.div_ceil(16) * 16 {
                    let slot = blocks_at + (model.sk_off[l] as usize + at / 16) * (2 * sk + 128) + 2 * sk + 2 * (at % 16);
                    let raw = self.sk_numbers.get(model.off[l] as usize + at).filter(|_| at < len).map_or([0, i16::MIN as u16, 0, 0], |v| {
                        let unit = |i: usize| v[i] as f64 / units[i];
                        [unit(0).round() as u16, unit(1).round() as i16 as u16, unit(2).ceil() as u16, unit(3).ceil() as u16]
                    });
                    (0..4).for_each(|i| self.out[slot + 32 * i..][..2].copy_from_slice(&raw[i].to_ne_bytes()));
                }
            }
            (0..4).for_each(|i| self.words[20 + i] = units[i].to_bits());
        }
        (self.words[16], self.words[17], self.words[18], self.words[19]) = (model.seg.kappa.to_bits(), self.bmax.to_bits(), 0, sk as u64);
        self.out[..8 * self.words.len()].copy_from_slice(bytes_of(&self.words));
        Ok(())
    }
}
