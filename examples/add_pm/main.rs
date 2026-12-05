//! D-ADD-PM: cost of adding `P × M` lanes in place (`add_pm`) against
//! decode → i32 → encode (`add_decoded`), per 64 lanes. Correctness lives in
//! `tests/add_pm.rs`; this only times the two paths on the host tier.
//!
//!   cargo run --release --example add_pm --features std
// `Pm::untouched` and the reference helpers are used by tests/add_pm.rs.
#[allow(dead_code)]
mod pm;

use std::hint::black_box;
use std::time::Instant;

use ndarray::simd::U8x64;
use pm::{add_decoded, add_pm, sub_pm, Pm};

fn blocks(n: usize, seed: u64) -> Vec<Pm> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let mut mag = [0u8; 64];
            for m in &mut mag {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *m = (s % 160) as u8;
            }
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            Pm {
                mag: U8x64::from_array(mag),
                pos: s,
            }
        })
        .collect()
}

fn time(name: &str, a: &[Pm], b: &[Pm], f: fn(Pm, Pm) -> (Pm, u64)) {
    let reps = 50;
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        let mut acc = 0u64;
        for (x, y) in a.iter().zip(b) {
            let (s, c) = f(black_box(*x), black_box(*y));
            acc ^= s.pos ^ c;
            black_box(s.mag);
        }
        black_box(acc);
        best = best.min(t.elapsed().as_nanos() as f64 / a.len() as f64);
    }
    println!("{name}: {best:.2} ns per 64 lanes (best of {reps})");
}

/// `mul_pm` from the library, on the probe's `Pm` (same fields).
fn mul_lib(a: Pm, b: Pm) -> (Pm, u64) {
    use ndarray::hpc::abakus::pm as lib;
    let p = lib::mul_pm(lib::Pm { mag: a.mag, pos: a.pos }, lib::Pm { mag: b.mag, pos: b.pos });
    let (l, carry) = p.into_saturated_parts();
    (Pm { mag: l.mag, pos: l.pos }, carry)
}

/// The magnitude work of `mul_pm` alone (widen, multiply, split, pack), no
/// polarity or presence glue: the numerical floor of the composition.
fn mul_mag_only(a: Pm, b: Pm) -> (Pm, u64) {
    use ndarray::simd::U16x32;
    let lo16 = U16x32::from_u8x64_lo(a.mag).mullo(U16x32::from_u8x64_lo(b.mag));
    let hi16 = U16x32::from_u8x64_hi(a.mag).mullo(U16x32::from_u8x64_hi(b.mag));
    let hi = lo16.shr(8).pack_saturate_u8(hi16.shr(8));
    let lo = lo16.shl(8).shr(8).pack_saturate_u8(hi16.shl(8).shr(8));
    // The whole high plane must stay observable, or its split and pack can be dropped.
    (Pm { mag: lo, pos: 0 }, black_box(hi).to_array()[0] as u64)
}

/// Decode to `Option<i32>`, multiply, re-encode (saturating at 255, carry
/// above it): the conventional path `mul_pm` replaces.
fn mul_decoded(a: Pm, b: Pm) -> (Pm, u64) {
    let (am, bm) = (a.mag.to_array(), b.mag.to_array());
    let mut mag = [0u8; 64];
    let (mut pos, mut carry) = (0u64, 0u64);
    for i in 0..64 {
        let x = pm::decode_lane(am[i], a.pos >> i & 1 == 1);
        let y = pm::decode_lane(bm[i], b.pos >> i & 1 == 1);
        if let (Some(x), Some(y)) = (x, y) {
            let v = x * y;
            mag[i] = v.unsigned_abs().min(255) as u8;
            pos |= u64::from(v >= 0) << i;
            carry |= u64::from(v.abs() > 255) << i;
        }
    }
    (
        Pm {
            mag: U8x64::from_array(mag),
            pos,
        },
        carry,
    )
}

/// `div_pm` (TiesEven, k = 1) from the library.
fn div_lib(a: Pm, b: Pm) -> (Pm, u64) {
    use ndarray::hpc::abakus::pm as lib;
    use ndarray::hpc::codec8::TiesEven;
    let q = lib::div_pm::<TiesEven>(lib::Pm { mag: a.mag, pos: a.pos }, lib::Pm { mag: b.mag, pos: b.pos }, 1);
    let (lo, hi, pos, by_zero) = q.into_byte_planes();
    black_box(hi); // keep the whole quotient observable
    (Pm { mag: lo, pos }, by_zero)
}

/// `div_pm` (TiesEven, k = 257) from the library.
fn div_lib_k257(a: Pm, b: Pm) -> (Pm, u64) {
    use ndarray::hpc::abakus::pm as lib;
    use ndarray::hpc::codec8::TiesEven;
    let q = lib::div_pm::<TiesEven>(lib::Pm { mag: a.mag, pos: a.pos }, lib::Pm { mag: b.mag, pos: b.pos }, 257);
    let (lo, hi, pos, by_zero) = q.into_byte_planes();
    black_box(hi); // keep the whole quotient observable
    (Pm { mag: lo, pos }, by_zero)
}

fn lib(x: Pm) -> ndarray::hpc::abakus::pm::Pm {
    ndarray::hpc::abakus::pm::Pm { mag: x.mag, pos: x.pos }
}
fn back(x: ndarray::hpc::abakus::pm::Pm) -> Pm {
    Pm { mag: x.mag, pos: x.pos }
}
fn cmp_lib(a: Pm, b: Pm) -> (Pm, u64) {
    let o = ndarray::hpc::abakus::pm::cmp_pm(lib(a), lib(b));
    (a, o.lt() ^ o.gt() ^ o.eq())
}
fn max_lib(a: Pm, b: Pm) -> (Pm, u64) {
    (back(ndarray::hpc::abakus::pm::max_pm(lib(a), lib(b))), 0)
}
fn avg_lib(a: Pm, b: Pm) -> (Pm, u64) {
    use ndarray::hpc::codec8::TiesEven;
    (back(ndarray::hpc::abakus::pm::avg_pm::<TiesEven>(lib(a), lib(b))), 0)
}
fn shr_lib(a: Pm, _b: Pm) -> (Pm, u64) {
    use ndarray::hpc::codec8::TiesEven;
    (back(ndarray::hpc::abakus::pm::shr_pm::<TiesEven>(lib(a), 3)), 0)
}
fn div_const_lib(a: Pm, _b: Pm) -> (Pm, u64) {
    use ndarray::hpc::codec8::TiesEven;
    let q = ndarray::hpc::abakus::pm::div_const_pm::<TiesEven>(lib(a), 7, false);
    let (lo, _, pos, z) = q.into_byte_planes();
    (Pm { mag: lo, pos }, z)
}
fn rem_lib(a: Pm, b: Pm) -> (Pm, u64) {
    let q = ndarray::hpc::abakus::pm::rem_pm(lib(a), lib(b));
    let (lo, _, pos, z) = q.into_byte_planes();
    (Pm { mag: lo, pos }, z)
}

fn div_prepared(a: Pm, _b: Pm) -> (Pm, u64) {
    use ndarray::hpc::abakus::pm::PmDivisor;
    use ndarray::hpc::codec8::TiesEven;
    use std::sync::OnceLock;
    static D: OnceLock<PmDivisor<TiesEven>> = OnceLock::new();
    let q = D.get_or_init(|| PmDivisor::new(7, false)).div(lib(a));
    let (lo, _, pos, z) = q.into_byte_planes();
    (Pm { mag: lo, pos }, z)
}

fn div_const_runtime(a: Pm, _b: Pm) -> (Pm, u64) {
    use ndarray::hpc::codec8::TiesEven;
    // The divisor known only at run time: no constant folding of the magic.
    let q = ndarray::hpc::abakus::pm::div_const_pm::<TiesEven>(lib(a), black_box(7), black_box(false));
    let (lo, _, pos, z) = q.into_byte_planes();
    (Pm { mag: lo, pos }, z)
}

fn main() {
    if cfg!(debug_assertions) {
        eprintln!("release build only");
        return;
    }
    #[cfg(target_arch = "x86_64")]
    println!(
        "# avx2={} avx512f={} avx512bw={} (runtime); built avx512bw={}",
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("avx512f"),
        std::arch::is_x86_feature_detected!("avx512bw"),
        cfg!(target_feature = "avx512bw")
    );
    let n = 4096; // 4096 blocks = 256 KiB of magnitudes per operand: L2-resident
    let (a, b) = (blocks(n, 0x1234_5678), blocks(n, 0x8765_4321));
    for _ in 0..2 {
        time("add_pm (in place)", &a, &b, add_pm);
        time("add_decoded (decode -> i32 -> encode)", &a, &b, add_decoded);
        time("sub_pm (negate, then add_pm)", &a, &b, sub_pm);
        time("mul_pm (in place, library)", &a, &b, mul_lib);
        time("mul magnitudes only (no polarity glue)", &a, &b, mul_mag_only);
        time("mul_decoded (decode -> i32 -> encode)", &a, &b, mul_decoded);
        time("div_pm (TiesEven, k = 1, per-position magic table)", &a, &b, div_lib);
        time("div_pm (TiesEven, k = 257, f32 floor quotient)", &a, &b, div_lib_k257);
        time("div_const_pm (TiesEven, d = -7, no division)", &a, &b, div_const_lib);
        time("div_const_pm (d = -7 known only at run time)", &a, &b, div_const_runtime);
        time("PmDivisor::div (prepared once, d = -7)", &a, &b, div_prepared);
        time("rem_pm (per-position magic table)", &a, &b, rem_lib);
        time("cmp_pm", &a, &b, cmp_lib);
        time("max_pm", &a, &b, max_lib);
        time("avg_pm (TiesEven)", &a, &b, avg_lib);
        time("shr_pm (TiesEven, s = 3)", &a, &b, shr_lib);
    }
}
