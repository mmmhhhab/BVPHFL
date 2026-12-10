//! Fixed-weight (Fixed column) 配置开关。
//!
//! 说明：
//! - 使用 Fixed 列承载权重时，VK 会绑定权重（验证端必须使用同一套权重对应的 VK）。
//! - 默认仅推理电路支持通过 `PROXYZK_FIXED_WEIGHTS=1` 开启（保持训练/互学习/DP 默认不受影响）。
//! - 可用 `PROXYZK_FIXED_WEIGHTS_SCOPE` 细粒度控制，例如：
//!   - `PROXYZK_FIXED_WEIGHTS_SCOPE=inference`（等价于仅推理）
//!   - `PROXYZK_FIXED_WEIGHTS_SCOPE=inference,training`
//!   - `PROXYZK_FIXED_WEIGHTS_SCOPE=all`
//!   - `PROXYZK_FIXED_WEIGHTS_SCOPE=none`
//! - 若未设置 `PROXYZK_FIXED_WEIGHTS_SCOPE`，则：
//!   - 推理：读取 `PROXYZK_FIXED_WEIGHTS`
//!   - 训练：读取 `PROXYZK_FIXED_WEIGHTS_TRAINING`
//!
//! 注意：训练电路若开启 fixed-weights，通常意味着“每轮权重不同 → 每轮 VK 不同”。
//!
//! VK 绑定粒度：
//! - `PROXYZK_FIXED_WEIGHTS_BINDING=minimal`：仅把“参与约束的权重”放到 Fixed（默认行为）。
//! - `PROXYZK_FIXED_WEIGHTS_BINDING=digest`：额外把“全模型权重摘要”写入 Fixed 列，使 VK/PK 绑定到摘要（不增加约束）。

use once_cell::sync::Lazy;
use std::collections::HashSet;
use std::env;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixedWeightsBindingMode {
    /// 仅把“参与约束的权重”放到 Fixed（默认行为）。
    Minimal,
    /// 额外把“全模型权重摘要”写入 Fixed 列，使 VK 绑定到摘要（不额外增加约束）。
    Digest,
}

fn env_flag_enabled(name: &str) -> Option<bool> {
    env::var(name).ok().map(|raw| {
        matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on" | "enable" | "enabled"
        )
    })
}

static FIXED_WEIGHTS_SCOPE: Lazy<Option<HashSet<String>>> = Lazy::new(|| {
    let raw = env::var("PROXYZK_FIXED_WEIGHTS_SCOPE").ok()?;
    let mut set = HashSet::new();
    for token in raw.split(',') {
        let token = token.trim().to_ascii_lowercase();
        if token.is_empty() {
            continue;
        }
        set.insert(token);
    }
    Some(set)
});

pub fn fixed_weights_binding_mode() -> FixedWeightsBindingMode {
    match env::var("PROXYZK_FIXED_WEIGHTS_BINDING")
        .ok()
        .map(|raw| raw.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("0") | Some("none") | Some("minimal") => FixedWeightsBindingMode::Minimal,
        Some("1") | Some("digest") | Some("all") | Some("bind") | Some("bound") => {
            FixedWeightsBindingMode::Digest
        }
        None => FixedWeightsBindingMode::Minimal,
        _ => FixedWeightsBindingMode::Minimal,
    }
}

pub fn fixed_weights_enabled_inference() -> bool {
    if let Some(scope) = FIXED_WEIGHTS_SCOPE.as_ref() {
        if scope.contains("none") {
            return false;
        }
        if scope.contains("all") {
            return true;
        }
        return scope.contains("inference");
    }
    env_flag_enabled("PROXYZK_FIXED_WEIGHTS").unwrap_or(false)
}

pub fn fixed_weights_enabled_training() -> bool {
    if let Some(scope) = FIXED_WEIGHTS_SCOPE.as_ref() {
        if scope.contains("none") {
            return false;
        }
        if scope.contains("all") {
            return true;
        }
        return scope.contains("training");
    }
    env_flag_enabled("PROXYZK_FIXED_WEIGHTS_TRAINING").unwrap_or(false)
}

// 互学习/DP 当前电路不直接承载“模型权重列”，这里提供统一的 scope 解析入口，
// 便于未来把可固定的常量/参数迁移到 Fixed 并绑定 VK。
pub fn fixed_weights_enabled_mutual() -> bool {
    if let Some(scope) = FIXED_WEIGHTS_SCOPE.as_ref() {
        if scope.contains("none") {
            return false;
        }
        if scope.contains("all") {
            return true;
        }
        return scope.contains("mutual");
    }
    env_flag_enabled("PROXYZK_FIXED_WEIGHTS_MUTUAL").unwrap_or(false)
}

pub fn fixed_weights_enabled_dp() -> bool {
    if let Some(scope) = FIXED_WEIGHTS_SCOPE.as_ref() {
        if scope.contains("none") {
            return false;
        }
        if scope.contains("all") {
            return true;
        }
        return scope.contains("dp");
    }
    env_flag_enabled("PROXYZK_FIXED_WEIGHTS_DP").unwrap_or(false)
}
