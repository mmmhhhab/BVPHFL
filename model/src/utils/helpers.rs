use halo2_proofs::arithmetic::Field;
use halo2curves::{bn256::Fr as Fp, ff::PrimeField};

use crate::utils::quantization::weight_scale_from_env;

const FP_MODULUS_LIMBS: [u64; 4] = [
    0x43e1f593f0000001,
    0x2833e84879b97091,
    0xb85045b68181585d,
    0x30644e72e131a029,
];

fn fp_repr_to_limbs(value: Fp) -> [u64; 4] {
    let repr = value.to_repr();
    let bytes = repr.as_ref();
    let mut limbs = [0u64; 4];
    for (i, limb) in limbs.iter_mut().enumerate() {
        let start = i * 8;
        let mut chunk = [0u8; 8];
        chunk.copy_from_slice(&bytes[start..start + 8]);
        *limb = u64::from_le_bytes(chunk);
    }
    limbs
}

fn limbs_to_u128(limbs: &[u64; 4]) -> Option<u128> {
    if limbs[3] != 0 || limbs[2] != 0 {
        return None;
    }
    Some(((limbs[1] as u128) << 64) | limbs[0] as u128)
}

fn sub_limbs(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut result = [0u64; 4];
    let mut borrow = 0u128;
    for i in 0..4 {
        let ai = a[i] as u128;
        let bi = b[i] as u128 + borrow;
        if ai >= bi {
            result[i] = (ai - bi) as u64;
            borrow = 0;
        } else {
            result[i] = (ai + (1u128 << 64) - bi) as u64;
            borrow = 1;
        }
    }
    result
}

fn clamp_f64_to_i128(value: f64) -> i128 {
    if value.is_nan() {
        return 0;
    }
    let max = i128::MAX as f64;
    let min = i128::MIN as f64;
    if value >= max {
        i128::MAX
    } else if value <= min {
        i128::MIN
    } else {
        value as i128
    }
}

fn quantize_float_to_i128(value: f64, scale: u64) -> i128 {
    let scaled = value * scale as f64;
    // Keep consistent with `onnx_witness_generator.py::_round_away_from_zero`:
    // round half away from zero (NOT bankers rounding).
    let rounded = if scaled.is_nan() {
        0.0
    } else if scaled >= 0.0 {
        (scaled + 0.5).floor()
    } else {
        (scaled - 0.5).ceil()
    };
    clamp_f64_to_i128(rounded)
}

pub fn i128_to_fp(value: i128) -> Fp {
    if value >= 0 {
        Fp::from(value as u64)
    } else {
        -Fp::from((-value) as u64)
    }
}

pub fn fp_to_i128(value: Fp) -> Option<i128> {
    let limbs = fp_repr_to_limbs(value);
    if let Some(u) = limbs_to_u128(&limbs) {
        if u <= i128::MAX as u128 {
            return Some(u as i128);
        }
    }
    let magnitude = sub_limbs(&FP_MODULUS_LIMBS, &limbs);
    if let Some(u) = limbs_to_u128(&magnitude) {
        if u <= i128::MAX as u128 {
            return Some(-(u as i128));
        }
    }
    None
}

pub fn fp_to_scaled_i128(value: Fp, scale: u64) -> Option<i128> {
    let scale_fp = Fp::from(scale);
    fp_to_i128(value * scale_fp)
}

pub fn float_to_fp(value: f64) -> Fp {
    let scale = weight_scale_from_env().max(1);
    let scaled = quantize_float_to_i128(value, scale);
    let inv = Fp::from(scale)
        .invert()
        .expect("weight scale must be invertible");
    i128_to_fp(scaled) * inv
}

pub fn fp_to_float(value: Fp) -> f64 {
    let scale = weight_scale_from_env().max(1);
    match fp_to_scaled_i128(value, scale) {
        Some(int_val) => (int_val as f64) / scale as f64,
        None => 0.0,
    }
}
