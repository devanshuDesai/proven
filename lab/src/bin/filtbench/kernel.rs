// One kernel as `driver` runs it. Included into a module where `calipers` names the kernel under
// test (the crate itself, or an earlier build of it under another name), so that two kernels can
// be searched in turn in one process.

use std::time::Instant;

pub struct Run {
    seg: calipers::Segment<'static>,
    s: calipers::Scratch,
}

/// A segment of these bytes (8-aligned), as a `driver::Kernel`.
pub fn open(bytes: &'static [u8]) -> Box<dyn crate::driver::Kernel> {
    Box::new(Run { seg: calipers::Segment::from_bytes(bytes).unwrap(), s: calipers::Scratch::default() })
}

/// A segment of `rows` (n x d, unit vectors) as pg_calipers builds one: the default options, cosine.
pub fn build(rows: &[f32], d: usize) -> Vec<u8> {
    let mut o = calipers::BuildOptions::default();
    o.metric = calipers::Metric::Cosine;
    let ids: Vec<u64> = (0..(rows.len() / d) as u64).collect();
    calipers::build(rows, d, &ids, &o).unwrap()
}

impl crate::driver::Kernel for Run {
    fn lists(&self) -> usize {
        self.seg.lists()
    }

    fn ids(&self) -> Vec<u64> {
        self.seg.ids().to_vec()
    }

    fn search(&mut self, q: &[f32], k: usize, probes: usize, tail: f64, bits: Option<&[u64]>) -> (f64, Vec<(u64, f64, f64)>) {
        let t = Instant::now();
        let hits = self.seg.search_with(q, k, probes, calipers::Tolerance::default(), bits, tail, &mut self.s);
        let us = t.elapsed().as_secs_f64() * 1e6;
        assert!(self.s.damage().is_none(), "damage reported on good bytes: {:?}", self.s.damage());
        (us, hits.iter().map(|h| (h.id, h.lower, h.upper)).collect())
    }

    fn counts(&self) -> [u64; 4] {
        [self.s.swept, self.s.passed, self.s.outlasted, self.s.finished]
    }
}
