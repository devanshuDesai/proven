#!/usr/bin/env bash
# Runs the crate's unsafe code under Miri, which stops at the first read or write outside what a
# pointer may touch, unaligned or uninitialized read, or broken borrow. Miri interprets the program
# (some ten thousand times slower than the machine), so it is given small tests: tests/miri.rs and
# the kernels' unit tests, once for each set of CPU features the crate has kernels for.
#
#   ./miri.sh                    every configuration, one after the other
#   ./miri.sh base neon          these only: base (plain x86-64), avx2, avx512 (with VNNI),
#                                neon (aarch64), dot (aarch64 with dotprod)
#   STACKED=1 ./miri.sh base     by Miri's Stacked Borrows, its older and stricter aliasing rules,
#                                instead of Tree Borrows
#   MIRI_TESTS="searches" ./miri.sh avx2     only the tests whose names hold this
#
# No ARM or AVX-512 machine is needed. It takes a nightly toolchain with Miri and its source:
#   rustup toolchain install nightly --component miri,rust-src
# (written with rustc 1.102.0-nightly, a27f10be2 of 2026-12-13; TOOLCHAIN names another).
set -euo pipefail
cd "$(dirname "$0")"
toolchain=${TOOLCHAIN:-nightly}
target_dir=${CARGO_TARGET_DIR:-$PWD/target}
export CALIPERS_MIRI_CASES=$target_dir/miri-cases

# The segments the suite searches, built outside Miri (most of the time would go there).
mkdir -p "$CALIPERS_MIRI_CASES"
cargo test --release --test miri

# As release builds run it: a debug assertion must not stop what Miri is to see.
export CARGO_INCREMENTAL=0 CARGO_PROFILE_TEST_DEBUG_ASSERTIONS=false CARGO_PROFILE_TEST_OVERFLOW_CHECKS=false
export CARGO_PROFILE_DEV_DEBUG_ASSERTIONS=false CARGO_PROFILE_DEV_OVERFLOW_CHECKS=false
# (the suite reads the segments' files, so Miri may not keep the program from them)
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-disable-isolation"
[ -n "${STACKED:-}" ] || MIRIFLAGS+=" -Zmiri-tree-borrows"
export MIRIFLAGS

[ $# -gt 0 ] || set -- base avx2 avx512 neon dot
avx2=+avx2,+fma,+f16c,+sse4.2,+popcnt
for config; do
    # (RUSTFLAGS set, even to nothing, takes the place of .cargo/config.toml's target-cpu=native)
    case $config in
        base) target=x86_64-unknown-linux-gnu flags= ;;
        avx2) target=x86_64-unknown-linux-gnu flags="-C target-feature=$avx2" ;;
        avx512) target=x86_64-unknown-linux-gnu flags="-C target-feature=$avx2,+avx512f,+avx512bw,+avx512vnni,+vpclmulqdq,+pclmulqdq" ;;
        neon) target=aarch64-unknown-linux-gnu flags= ;;
        dot) target=aarch64-unknown-linux-gnu flags="-C target-feature=+dotprod" ;;
        *) echo "no configuration $config: base, avx2, avx512, neon, dot" >&2; exit 2 ;;
    esac
    echo "== $config"
    RUSTFLAGS=$flags CARGO_TARGET_DIR=$target_dir/miri-$config \
        cargo "+$toolchain" miri test --target "$target" --lib --test miri --no-fail-fast -- ${MIRI_TESTS:-}
done
