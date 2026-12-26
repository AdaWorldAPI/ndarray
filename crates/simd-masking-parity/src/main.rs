//! Native / qemu entry: run the shared masking parity program and exit
//! non-zero on the first mismatch. The cfg lines it prints are a LOG of which
//! realization this binary was built as — the checks themselves never branch
//! on them (the whole point is that the same program runs under every arm).

fn main() {
    println!(
        "simd-masking-parity: arch={} avx2={} avx512f={} neon={} simd128={} nightly-simd={}",
        std::env::consts::ARCH,
        cfg!(target_feature = "avx2"),
        cfg!(target_feature = "avx512f"),
        cfg!(target_feature = "neon"),
        cfg!(target_feature = "simd128"),
        cfg!(feature = "nightly-simd"),
    );
    match simd_masking_parity::ieee_digest() {
        Ok(d) => println!("ieee-digest={d:#018x} (golden {:#018x})", simd_masking_parity::IEEE_GOLDEN),
        Err(code) => println!("ieee-digest: lane differs from the scalar IEEE operation, code = {code:#x}"),
    }
    println!(
        "unary-digest={:#018x} (golden {:#018x})",
        simd_masking_parity::unary_digest(),
        simd_masking_parity::UNARY_GOLDEN
    );
    let rc = simd_masking_parity::run();
    if rc != 0 {
        eprintln!("simd-masking-parity FAILED: code = {rc:#x} (see src/lib.rs)");
        std::process::exit(1);
    }
    println!(
        "simd-masking-parity OK: {} check groups bit-identical to their scalar / bit-serial references",
        simd_masking_parity::CHECKS
    );
}
