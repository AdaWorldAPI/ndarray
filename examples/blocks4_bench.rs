//! ns per weight of the 4-bit products against unpacking into `gemm_f32_wide`.
//!
//! `cargo run --release --example blocks4_bench`; one core, best of 9.

use std::hint::black_box;
use std::time::Instant;

use ndarray::simd::{gemm_f32_wide, matmul_blocks4_f32, matmul_blocks4_i8, Blocks4};
use ndarray::Array2;

fn best(work: usize, mut f: impl FnMut()) -> f64 {
    let one = |f: &mut dyn FnMut()| {
        let t = Instant::now();
        f();
        t.elapsed().as_nanos() as f64
    };
    (0..9).map(|_| one(&mut f)).fold(f64::INFINITY, f64::min) / work as f64
}

fn main() {
    println!(
        "avx512f={} avx512vnni={} avx2={}",
        cfg!(target_feature = "avx512f"),
        cfg!(target_feature = "avx512vnni"),
        cfg!(target_feature = "avx2")
    );
    println!("{:>5} {:>6} {:>6} {:>9} {:>9} {:>9}", "m", "k", "n", "f32", "i8", "unpack");
    for (m, k, n) in [(1, 1024, 512), (1, 1024, 4096), (1, 1024, 65536), (16, 1024, 4096), (64, 1024, 1024)] {
        let blocks = k / 32;
        let codes: Vec<u8> = (0..n * k / 2).map(|i| (i * 37 % 251) as u8).collect();
        let zeros: Vec<u8> = (0..n * blocks / 2).map(|i| (i * 53 % 241) as u8).collect();
        let scales: Vec<f32> = (0..n * blocks)
            .map(|i| 0.01 + (i % 7) as f32 * 0.001)
            .collect();
        let w = Blocks4::padded(n, k, 32, &codes, &scales, Some(&zeros)).unwrap();
        let a = Array2::from_shape_fn((m, k), |(i, k)| ((i * 31 + k) as f32).sin());
        let mut y = Array2::zeros((m, n));
        let work = m * n * k;
        let f32s = best(work, || matmul_blocks4_f32(black_box(a.view()), &w, y.view_mut()));
        let i8s = best(work, || matmul_blocks4_i8(black_box(a.view()), &w, y.view_mut()));
        let mut rows = Array2::<f32>::zeros((n, k));
        let unpack = best(work, || {
            for (r, mut row) in rows.rows_mut().into_iter().enumerate() {
                w.unpack_row(r, row.as_slice_mut().unwrap());
            }
            gemm_f32_wide(1.0, black_box(a.view()), rows.t(), 0.0, None, y.view_mut());
        });
        println!("{m:>5} {k:>6} {n:>6} {f32s:>9.4} {i8s:>9.4} {unpack:>9.4}");
    }
}
