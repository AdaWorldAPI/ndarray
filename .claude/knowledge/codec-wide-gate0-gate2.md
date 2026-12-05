# Codec10 / Codec11: Gate 0 (code space) and Gate 2 (exact product)

READ BY: anyone deciding the Codec10/11 code space or choosing an arithmetic layout for 10/11-bit P×M values (EXO-537).

Status: research only. No library API and no Codec9 change. The code-space choice is the operator's; this file states its costs.

## Gate 0: the code space

| | symmetric | asymmetric |
|---|---|---|
| Codec10 range | −511..+511 + never touched | −511..+512, no absent code |
| Codec11 range | −1023..+1023 + never touched | −1023..+1024, no absent code |
| Codewords used | all 1024 / 2048: P=0,M=0 is never touched, P=1,M=0 is +0 (the Codec9 law) | all 1024 / 2048 as numbers |
| Missingness | in the code, as in Codec9 | needs a contract outside the code: a second presence plane (the brief forbids it) or no absence at all |
| NEG closed | yes: P flip on a nonzero magnitude | no: −(+512) and −(+1024) have no code, the same hole as `i8::MIN`, mirrored |
| ABS closed | yes | yes: ABS(−511) = 511 |
| Magnitude width | 9 / 10 bits, same for both signs | 10 / 11 bits, but only for one value |
| Polarity laws (`lift_odd` / `lift_even` / `lift_xor`) | carry over unchanged | `lift_odd` breaks at the top code (an odd function of +512 needs −512) |
| Width-dependent contracts (`PmProduct`, `PmSum` carry, `MAC_STEPS`) | need wider forms: an exact product reaches 511² = 261 121 (18 bits) / 1023² (20 bits), past `PmProduct`'s two bytes | the same, plus the one-sided top code |

So the asymmetric range costs NEG closure and the never-touched code. The symmetric range keeps the polarity laws, but not the width-dependent contracts in the last row; those need new carriers either way. A numeric-only asymmetric encoding is coherent as a separate encoding, but it is not a P×M codec in the Codec9 sense. Every P×M algebra in `abakus::pm` assumes the symmetric shape.

## Gate 2: the exact magnitude product

Probe: `examples/codec_wide`. A = a + 256·h, with a a u8 low byte and h in 0..=1 (Codec10) or 0..=3 (Codec11).

Arms:
- **SPLIT crosswise:** a in a `U8x64`, h as one or two `u64` bitplanes. A·B = a·b + 256·(a·k + b·h) + 65536·h·k.
  - a·b: `u8 × u8` `mullo` on reinterpreted `u16` lanes.
  - Cross terms: masked selections of low bytes, shifted for the `2·h1` digit.
  - h·k: AND of masks.
  - The result is assembled in four `u32` stripes with shift and add.
- **NATIVE:** the full magnitude in `u16` lanes; `mullo` + `mul_high`, joined into `u32` by reinterpret.
- **DECODE + NATIVE:** split planes widened to `u16` lanes, then NATIVE.

Evidence:
- Both arms equal a u64 oracle on every pair of magnitudes in 0..=511 (Codec10, 512²) and 0..=1023 (Codec11, 1024²). That covers the symmetric ranges only; the asymmetric endpoints +512 / +1024 are not tested.
- Disables, each tripping the oracle: W1 a·k term dropped; W2 h·k term dropped; W3 digit weight 2^d ignored; W4 h·k as OR; W5 native high half dropped.

ns per 64-lane product (best of 50, two passes, slices black-boxed once, the three arms interleaved per sample with a rotating first arm). AVX-512 is the default config on an avx512bw Xeon; AVX2 is `.cargo/config-v3.toml`:

| arm | Codec10 AVX-512 | Codec10 AVX2 | Codec11 AVX-512 | Codec11 AVX2 |
|---|---|---|---|---|
| NATIVE u16 | 3.7–4.5 | 4.7–4.8 | 3.6 | 4.7–4.8 |
| DECODE split → u16, then NATIVE | 7.9–9.0 | 23.7–23.8 | 8.6 | 32.1–32.9 |
| SPLIT crosswise | 8.9–9.4 | 26.2 | 20.1 | 82–85 |

Bytes per 64 lanes, including P: split 80 (Codec10) / 88 (Codec11); native u16 136.

Findings:
- The crosswise product never wins. It is 2.0–2.4× (Codec10) and 4.4–5.6× (Codec11) the native cost on AVX-512, and 5.5–18× on AVX2. Each extra high digit adds two masked selections and widenings plus 2H−1 more AND terms. The native arm is one `mullo` and one `mul_high` whatever the width.
- REFUSE split crosswise as the compute form.
- Split planes remain a candidate storage form: 80 / 88 bytes against 136, decoded to `u16` at use. Decoding costs 2.0–2.4× native per product on AVX-512, and 5–7× on AVX2 (whose `U8x64` masks are array-backed). It pays only if a workload is bandwidth-bound enough for the 35–41 % smaller footprint to exceed that. Not measured; the probe's data is L2-resident.
- An earlier probe run boxed each element and timed a 128-byte struct copy, which put NATIVE behind DECODE. Box slices, not elements.

Not covered: Gate 1 (add/sub, carry and demotion, order); Gate 3 (LUT10/11, division); Gate 4 (all backends, distributions, streamed bandwidth, relevance to resident Cube/NSL/NNUE). HalfKA |w| = 1294 exceeds Codec11, so no NNUE re-encoding follows from this.
