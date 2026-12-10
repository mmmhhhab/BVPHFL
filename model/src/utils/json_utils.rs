use std::{fs, path::Path};

use anyhow::{anyhow, Context, Result};
use halo2_proofs::arithmetic::Field;
use halo2curves::bn256::Fr as Fp;
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct GradientFileRecord {
    pub gradients: Vec<Fp>,
    pub learning_rate: Fp,
    pub optimizer: Option<String>,
    pub source: Option<String>,
    pub momentum: Option<f64>,
    pub use_private_sgd: Option<bool>,
    pub noise_multiplier: Option<f64>,
}

fn pow10_fp(power: usize) -> Fp {
    let mut acc = Fp::one();
    for _ in 0..power {
        acc *= Fp::from(10u64);
    }
    acc
}

pub fn decimal_str_to_fp(raw: &str) -> Result<Fp> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(anyhow!("无法解析空字符串为数值"));
    }

    let mut rest = s;
    let mut sign = 1i8;
    if let Some(stripped) = rest.strip_prefix('-') {
        sign = -1;
        rest = stripped;
    } else if let Some(stripped) = rest.strip_prefix('+') {
        rest = stripped;
    }

    if rest.eq_ignore_ascii_case("nan")
        || rest.eq_ignore_ascii_case("inf")
        || rest.eq_ignore_ascii_case("-inf")
    {
        return Err(anyhow!("不支持的浮点格式: {}", raw));
    }

    let mut exponent: i32 = 0;
    if let Some(idx) = rest.find(|c| c == 'e' || c == 'E') {
        let exp_part = &rest[idx + 1..];
        exponent = exp_part
            .parse::<i32>()
            .map_err(|e| anyhow!("解析科学计数法指数失败 ({}): {}", raw, e))?;
        rest = &rest[..idx];
    }

    let mut denom_power: i32 = 0;
    let mut digits = String::new();
    if let Some(dot_idx) = rest.find('.') {
        let int_part = &rest[..dot_idx];
        let frac_part = &rest[dot_idx + 1..];
        if !int_part.is_empty() {
            digits.push_str(int_part);
        } else {
            digits.push('0');
        }
        digits.push_str(frac_part);
        denom_power = frac_part.len() as i32;
    } else if rest.is_empty() {
        digits.push('0');
    } else {
        digits.push_str(rest);
    }

    if digits.chars().all(|c| c == '0') {
        return Ok(Fp::zero());
    }

    let ten = Fp::from(10u64);
    let mut numerator_fp = Fp::zero();
    for ch in digits.chars() {
        if !ch.is_ascii_digit() {
            return Err(anyhow!("遇到非数字字符 `{}` 于 `{}`", ch, raw));
        }
        numerator_fp *= ten;
        numerator_fp += Fp::from((ch as u8 - b'0') as u64);
    }

    if exponent > 0 {
        let pow = pow10_fp(exponent as usize);
        numerator_fp *= pow;
    } else if exponent < 0 {
        denom_power = denom_power
            .checked_add((-exponent) as i32)
            .ok_or_else(|| anyhow!("指数过大，无法转换: {}", raw))?;
    }

    let mut denom_fp = Fp::one();
    if denom_power > 0 {
        denom_fp = pow10_fp(denom_power as usize);
    }

    let denom_inv = Option::<Fp>::from(denom_fp.invert())
        .ok_or_else(|| anyhow!("10 的幂在当前模数下不可逆，请检查输入: {}", raw))?;
    let mut value = numerator_fp * denom_inv;

    if sign == -1 {
        value = -value;
    }

    Ok(value)
}

pub fn json_value_to_fp(value: &Value) -> Result<Fp> {
    match value {
        Value::Number(n) => decimal_str_to_fp(&n.to_string()),
        Value::String(s) => decimal_str_to_fp(s),
        _ => Err(anyhow!("无法将 JSON 值转换为有限域元素: {:?}", value)),
    }
}

pub fn json_value_to_f64(value: &Value) -> Result<f64> {
    match value {
        Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| anyhow!("无法将 JSON 数字转换为 f64: {:?}", value)),
        Value::String(s) => s
            .trim()
            .parse::<f64>()
            .map_err(|e| anyhow!("解析浮点字符串失败 ({}): {}", s, e)),
        _ => Err(anyhow!("无法将 JSON 值转换为 f64: {:?}", value)),
    }
}

pub fn f64_to_fp(val: f64) -> Result<Fp> {
    if !val.is_finite() {
        return Err(anyhow!("数值 {:?} 不是有限值，无法转换为有限域元素", val));
    }
    decimal_str_to_fp(&format!("{:.18e}", val))
}

pub fn read_fp_array(json: &Value, key: &str) -> Result<Vec<Fp>> {
    let arr = json
        .get(key)
        .ok_or_else(|| anyhow!("在 JSON 中未找到键 `{}`", key))?
        .as_array()
        .ok_or_else(|| anyhow!("键 `{}` 不是数组", key))?;
    arr.iter()
        .enumerate()
        .map(|(idx, item)| {
            json_value_to_fp(item).with_context(|| format!("解析 {}[{}] 失败", key, idx))
        })
        .collect()
}

pub fn read_f64_array(json: &Value, key: &str) -> Result<Vec<f64>> {
    let arr = json
        .get(key)
        .ok_or_else(|| anyhow!("在 JSON 中未找到键 `{}`", key))?
        .as_array()
        .ok_or_else(|| anyhow!("键 `{}` 不是数组", key))?;
    arr.iter()
        .enumerate()
        .map(|(idx, item)| {
            json_value_to_f64(item).with_context(|| format!("解析 {}[{}] 失败", key, idx))
        })
        .collect()
}

pub fn read_json_file(path: &Path) -> Result<Value> {
    let text =
        fs::read_to_string(path).with_context(|| format!("读取 JSON 文件 {:?} 失败", path))?;
    let json = serde_json::from_str(&text).with_context(|| format!("解析 JSON {:?} 失败", path))?;
    Ok(json)
}

pub fn read_fp_array_from_file(path: &Path, key: &str) -> Result<Vec<Fp>> {
    let json = read_json_file(path)?;
    read_fp_array(&json, key)
}

pub fn read_f64_array_from_file(path: &Path, key: &str) -> Result<Vec<f64>> {
    let json = read_json_file(path)?;
    read_f64_array(&json, key)
}

pub fn load_gradients_and_lr_from_file(path: &Path) -> Result<(Vec<Fp>, Fp)> {
    let record = load_gradient_record_from_file(path)?;
    Ok((record.gradients, record.learning_rate))
}

pub fn load_gradient_record_from_file(path: &Path) -> Result<GradientFileRecord> {
    let json = read_json_file(path)?;
    let gradients = read_fp_array(&json, "gradients")?;
    let lr_value = json
        .get("learning_rate")
        .ok_or_else(|| anyhow!("在 {:?} 中未找到键 `learning_rate`", path))?;
    let learning_rate = json_value_to_fp(lr_value)
        .with_context(|| format!("解析 {:?} -> learning_rate 失败", path))?;
    let optimizer = json
        .get("optimizer")
        .and_then(|v| v.as_str())
        .map(|v| v.trim().to_ascii_lowercase());
    let source = json
        .get("source")
        .and_then(|v| v.as_str())
        .map(|v| v.trim().to_string());
    let momentum = json.get("momentum").and_then(|v| json_value_to_f64(v).ok());
    let use_private_sgd = json.get("use_private_sgd").and_then(|v| match v {
        Value::Bool(flag) => Some(*flag),
        Value::Number(n) => n.as_i64().map(|x| x != 0),
        Value::String(s) => {
            let norm = s.trim().to_ascii_lowercase();
            Some(matches!(norm.as_str(), "1" | "true" | "yes" | "on"))
        }
        _ => None,
    });
    let noise_multiplier = json
        .get("noise_multiplier")
        .and_then(|v| json_value_to_f64(v).ok());

    Ok(GradientFileRecord {
        gradients,
        learning_rate,
        optimizer,
        source,
        momentum,
        use_private_sgd,
        noise_multiplier,
    })
}
