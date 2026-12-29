//! The real weights are not in the repository. These tests use a small-signal
//! network with drawn weights in Opus's own file format; `opus` below is what the C
//! code of Opus 02ba31e made of the same file and the same features.

use super::*;

/// Name, inputs, outputs, 8-bit too, bias.
const LAYERS: [(&str, usize, usize, bool, bool); 20] = [
    ("cond_net_pembed", 224, 12, false, true),
    ("cond_net_fdense1", 32, 64, false, true),
    ("cond_net_fconv1", 192, 128, true, true),
    ("cond_net_fdense2", 128, 320, true, true),
    ("sig_net_cond_gain_dense", 80, 1, false, true),
    ("sig_net_fwc0_conv", 328, 192, true, true),
    ("sig_net_fwc0_glu_gate", 192, 192, true, true),
    ("sig_net_gru1_input", 272, 480, true, false),
    ("sig_net_gru1_recurrent", 160, 480, true, false),
    ("sig_net_gru2_input", 240, 384, true, false),
    ("sig_net_gru2_recurrent", 128, 384, true, false),
    ("sig_net_gru3_input", 208, 384, true, false),
    ("sig_net_gru3_recurrent", 128, 384, true, false),
    ("sig_net_gru1_glu_gate", 160, 160, true, true),
    ("sig_net_gru2_glu_gate", 128, 128, true, true),
    ("sig_net_gru3_glu_gate", 128, 128, true, true),
    ("sig_net_skip_glu_gate", 128, 128, true, true),
    ("sig_net_skip_dense", 688, 128, true, true),
    ("sig_net_sig_dense_out", 128, 40, true, true),
    ("sig_net_gain_dense_out", 192, 4, false, true),
];

struct Draw(u32);

impl Draw {
    /// Within ±64, as in Opus's weights: its AVX2 path adds pairs of products in 16 bits.
    fn next(&mut self) -> i8 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (((self.0 >> 16) % 129) as i32 - 64) as i8
    }
}

fn record(blob: &mut Vec<u8>, name: &str, data: &[u8]) {
    let mut head = [0u8; 64];
    head[..4].copy_from_slice(b"DNNw");
    head[12..16].copy_from_slice(&(data.len() as i32).to_le_bytes());
    head[16..20].copy_from_slice(&(data.len().next_multiple_of(64) as i32).to_le_bytes());
    head[20..20 + name.len()].copy_from_slice(name.as_bytes());
    blob.extend_from_slice(&head);
    blob.extend_from_slice(data);
    blob.resize(blob.len().next_multiple_of(64), 0);
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Opus computes a layer in 32 bits as soon as its file has 32-bit weights, so its
/// 8-bit result comes from a file without them.
fn weights(precision: Precision) -> Vec<u8> {
    let (mut draw, mut blob) = (Draw(20_261_229), Vec::new());
    for (name, inputs, outputs, small, biased) in LAYERS {
        let blocks: Vec<i8> = (0..inputs * outputs).map(|_| draw.next()).collect();
        let scale = 1.0 / (5000.0 * (inputs as f32).sqrt());
        let bias: Vec<f32> = (0..outputs)
            .map(|_| if biased { f32::from(draw.next()) / 160.0 } else { 0.0 })
            .collect();
        let (mut columns, mut sums) = (vec![0.0; inputs * outputs], vec![0i32; outputs]);
        for (k, &w) in blocks.iter().enumerate() {
            let (i, o) = if small {
                let (block, r, j) = (k / 32, k % 32 / 4, k % 4);
                (block % (inputs / 4) * 4 + j, block / (inputs / 4) * 8 + r)
            } else {
                (k / outputs, k % outputs)
            };
            columns[i * outputs + o] = 127.0 * scale * f32::from(w);
            sums[o] += i32::from(w);
        }
        if !small || precision == Precision::F32 {
            record(&mut blob, &format!("{name}_weights_float"), &bytes(&columns));
        }
        if biased {
            record(&mut blob, &format!("{name}_bias"), &bytes(&bias));
        }
        if small {
            let raw: Vec<u8> = blocks.iter().flat_map(|w| w.to_le_bytes()).collect();
            record(&mut blob, &format!("{name}_weights_int8"), &raw);
            record(&mut blob, &format!("{name}_scale"), &bytes(&vec![scale; outputs]));
            let offset: Vec<f32> = bias
                .iter()
                .zip(&sums)
                .map(|(b, &s)| b - 127.0 * scale * s as f32)
                .collect();
            record(&mut blob, &format!("{name}_subias"), &bytes(&offset));
        }
    }
    blob
}

/// Twelve frames; the pitch runs from 256 samples (62.5 Hz) to 56 samples.
fn features() -> Vec<[f32; FEATURES]> {
    let mut draw = Draw(7);
    (0..12)
        .map(|k| {
            let mut f = [0.0; FEATURES];
            f.iter_mut()
                .for_each(|x| *x = f32::from(draw.next()) / 32.0);
            f[PITCH] = -1.5 + 0.2 * k as f32;
            f[VOICING] = 0.25;
            f
        })
        .collect()
}

fn sound(model: &Fargan, features: &[[f32; FEATURES]]) -> Vec<f32> {
    let mut voice = model.voice(&features[0]).unwrap();
    let mut out = vec![0.0; FRAME * features.len()];
    for (f, pcm) in features.iter().zip(out.chunks_exact_mut(FRAME)) {
        model.speak(&mut voice, f, pcm.try_into().unwrap()).unwrap();
    }
    out
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    // `f32::max` would skip a NaN
    assert!(a.iter().chain(b).all(|x| x.is_finite()));
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

/// Every 40th sample of Opus, with the approximate reciprocal in `vec_avx.h` replaced
/// by a division.
const OPUS_INT8: [f32; 48] = [
    1.6004059, 1.1761261, 0.6691582, 0.57029676, 1.3858187, 1.4566777, 0.6068411, 0.54559886, 0.99186957, 0.70404994,
    0.9732181, 0.45804384, 0.92546296, 0.95830786, 0.95195806, 0.28190595, 0.6972489, 0.7129421, 0.9128402, 0.5410716,
    2.539744, 0.6569084, 1.5916898, 0.6185421, 0.53637725, 0.4682719, 0.92528206, 1.1287113, 2.0807898, 0.72868097,
    1.0291523, 0.50491506, 1.3639758, 0.43841457, 0.8149163, 0.9957627, 0.9323453, 0.72443175, 1.3391774, 0.61268103,
    1.2152513, 0.97492325, 0.6929842, 0.4223467, 0.8065885, 0.6380917, 0.87222636, 0.8936138,
];
const OPUS_F32: [f32; 48] = [
    1.5893202, 1.1747181, 0.6649976, 0.56639963, 1.3769763, 1.4583797, 0.60167694, 0.5471847, 0.99220335, 0.7055803,
    0.9746237, 0.45919898, 0.9345789, 0.956994, 0.95940316, 0.28337458, 0.69261676, 0.71543336, 0.92143035, 0.5387048,
    2.5486417, 0.655455, 1.5895319, 0.61914724, 0.53700364, 0.46700847, 0.92440844, 1.1398809, 2.0605676, 0.724926,
    1.0227678, 0.5037577, 1.3679678, 0.43752682, 0.8089198, 0.9976452, 0.92571956, 0.7280295, 1.3354765, 0.615535,
    1.2162086, 0.97507614, 0.6894189, 0.4260013, 0.807258, 0.6330303, 0.8792783, 0.8937691,
];

fn model(precision: Precision) -> Fargan {
    Fargan::from_opus(&weights(precision), precision).unwrap()
}

#[test]
fn sounds_like_opus() {
    for (precision, opus) in [(Precision::Int8, OPUS_INT8), (Precision::F32, OPUS_F32)] {
        let out = sound(&model(precision).with_opus_pitch_range(), &features());
        let some: Vec<f32> = out.iter().skip(39).step_by(40).copied().collect();
        let off = worst(&some, &opus);
        assert!(off < 2e-5, "{precision:?}: off by {off}");
    }
}

#[test]
fn low_pitches_are_raised_to_the_limit() {
    let low = features();
    let mut raised = low.clone();
    for f in &mut raised {
        f[PITCH] = f[PITCH].max((256.0f32 / 252.0).log2() - 1.5);
    }
    assert_ne!(low, raised);
    let limited = model(Precision::Int8);
    assert_eq!(limited.prepare(&low[0]).unwrap().1, LONGEST_PERIOD);
    let out = sound(&limited, &low);
    let opus = model(Precision::Int8).with_opus_pitch_range();
    assert_eq!(opus.prepare(&low[0]).unwrap().1, 256);
    assert_eq!(out, sound(&opus, &raised));
    assert_ne!(out, sound(&opus, &low));
}

#[test]
fn a_cloned_voice_goes_on_alike_and_apart() {
    let (model, f) = (model(Precision::Int8), features());
    let mut a = model.voice(&f[0]).unwrap();
    let mut pcm = [[0.0; FRAME]; 2];
    model.speak(&mut a, &f[0], &mut pcm[0]).unwrap();
    let mut b = a.clone();
    model.speak(&mut a, &f[1], &mut pcm[0]).unwrap();
    model.speak(&mut b, &f[1], &mut pcm[1]).unwrap();
    assert_eq!(pcm[0], pcm[1]);
    model.speak(&mut b, &f[7], &mut pcm[1]).unwrap();
    model.speak(&mut a, &f[2], &mut pcm[0]).unwrap();
    assert_ne!(pcm[0], pcm[1]);
}

#[test]
fn unusable_features_change_nothing() {
    let (model, f) = (model(Precision::Int8), features());
    let mut voice = model.voice(&f[0]).unwrap();
    let (before, mut pcm) = (voice.clone(), [7.0; FRAME]);
    for bad in [f32::NAN, f32::INFINITY, -1e7] {
        let mut g = f[1];
        g[3] = bad;
        assert_eq!(model.speak(&mut voice, &g, &mut pcm), Err(FarganError::Feature(3)));
        assert_eq!(model.voice(&g), Err(FarganError::Feature(3)));
    }
    assert_eq!(voice, before);
    assert_eq!(pcm, [7.0; FRAME]);
}

#[test]
fn extreme_features_stay_finite() {
    for precision in [Precision::Int8, Precision::F32] {
        for x in [FEATURE_LIMIT, -FEATURE_LIMIT] {
            let out = sound(&model(precision), &[[x; FEATURES]; 4]);
            assert!(out.iter().all(|x| x.is_finite()), "{precision:?} {x}");
        }
    }
}

#[test]
fn broken_files_are_refused() {
    let blob = weights(Precision::Int8);
    // Anywhere but between two records a cut is noticed there, and else as an absence.
    for cut in (0..blob.len()).step_by(4_001).chain([0, 63, 64, 65]) {
        assert!(Fargan::from_opus(&blob[..cut], Precision::Int8).is_err(), "cut at {cut}");
    }
    assert_eq!(
        Fargan::from_opus(&blob, Precision::F32).unwrap_err(),
        FarganError::Missing("cond_net_fconv1_weights_float".into())
    );

    let with = |name: &str, data: &[u8]| {
        let mut b = blob.clone();
        record(&mut b, name, data);
        Fargan::from_opus(&b, Precision::Int8).unwrap_err()
    };
    let name = "sig_net_gru2_input_scale";
    assert_eq!(
        with(name, &[0; 8]),
        FarganError::Size {
            name: name.into(),
            expected: 1536,
            found: 8
        }
    );
    assert_eq!(with(name, &bytes(&[f32::NAN; 384])), FarganError::Weight(name.into()));

    for (at, value) in [(12, -1), (12, i32::MAX), (16, -1), (16, i32::MAX), (16, 0)] {
        let mut b = blob.clone();
        b[at..at + 4].copy_from_slice(&i32::to_le_bytes(value));
        assert_eq!(Fargan::from_opus(&b, Precision::Int8).unwrap_err(), FarganError::Record(0));
    }
}
