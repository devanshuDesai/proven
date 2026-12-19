//! filtbench: searches of Cohere-like data under filters that keep one row in N, timed and checked
//! (see `driver`). Built with this crate's kernel alone; an A/B harness includes `driver.rs` and
//! `kernel.rs` once for each of two kernels, to search them in turn in one process.

mod driver;
mod kernel;

fn main() {
    driver::main(&[("kernel", kernel::open, kernel::build)]);
}
