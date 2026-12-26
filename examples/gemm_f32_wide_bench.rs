//! `gemm_f32_wide` (exact f64 products) against the f32 `matmul_f32_batched`.
//! Prints ns per multiply-add; best of 9 interleaved rounds.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
fn main() {
    use ndarray::{Array2, Axis};
    use std::hint::black_box;
    println!("avx512f={}", cfg!(target_feature = "avx512f"));
    for (m, n, k, t) in [
        (1usize, 200usize, 256usize, true),
        (1, 1000, 1280, true),
        (32, 200, 256, true),
        (64, 64, 64, false),
        (256, 256, 256, false),
        (128, 768, 768, false),
        (128, 1536, 384, false),
        (128, 128, 32, false),
    ] {
        let f = |i: usize, j: usize| ((i * 7 + j * 13) % 97) as f32 * 0.31 - 11.0;
        let a = Array2::from_shape_fn((m, k), |(i, j)| f(i, j));
        let b = if t {
            Array2::from_shape_fn((n, k), |(i, j)| f(j, i))
        } else {
            Array2::from_shape_fn((k, n), |(i, j)| f(i, j))
        };
        let bv = if t { b.t() } else { b.view() };
        let mut out = Array2::<f32>::zeros((m, n));
        let reps = (20_000_000 / (m * n * k)).max(1);
        let (mut wide, mut single) = (f64::MAX, f64::MAX);
        for _ in 0..9 {
            let s = std::time::Instant::now();
            for _ in 0..reps {
                ndarray::simd::gemm_f32_wide(1.0, black_box(a.view()), bv, 0.0, None, out.view_mut());
            }
            wide = wide.min(s.elapsed().as_nanos() as f64);
            let s = std::time::Instant::now();
            for _ in 0..reps {
                ndarray::simd::matmul_f32_batched(
                    black_box(a.view()).insert_axis(Axis(0)),
                    bv.insert_axis(Axis(0)),
                    out.view_mut().insert_axis(Axis(0)),
                )
                .unwrap();
            }
            single = single.min(s.elapsed().as_nanos() as f64);
        }
        let ops = (reps * m * n * k) as f64;
        println!(
            "{m}x{k} . {k}x{n} transposed={t}: wide {:.4} f32 {:.4} ratio {:.2}",
            wide / ops,
            single / ops,
            wide / single
        );
    }
}
#[cfg(not(all(target_arch = "x86_64", feature = "std")))]
fn main() {}
