//! 聚合策略：已验证更新集合筛选、staleness/freshness 检查、拒绝原因与审计日志。

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RejectionReason {
    VerificationFailed,
    MissingRoundMeta,
    MissingFreshnessMeta,
    FutureRound,
    FutureTimestamp,
    StaleRound,
    StaleByAge,
    ExpiredByTtl,
    DuplicateClient,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AggregationDecision {
    Aggregate,
    KeepPreviousModel,
    Abort,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct AggregationPolicyConfig {
    /// 当前全局轮次（用于 round staleness 评估）
    pub current_round: u64,
    /// 当前时间戳（Unix 秒）
    pub now_unix_secs: u64,
    /// 最少可聚合的 verified updates 数量
    pub min_verified_set: usize,
    /// 最大可接受 round staleness（current_round - source_round）
    pub max_staleness_rounds: Option<u64>,
    /// 最大可接受 age（now - received_at/produced_at）
    pub max_age_secs: Option<u64>,
    /// verified set 为空时，是否保守回退到“保持上一轮模型”
    pub allow_empty_verified_set_fallback: bool,
    /// verified set 过小时，是否保守回退到“保持上一轮模型”
    pub allow_small_verified_set_fallback: bool,
    /// 缺少 round 元数据是否拒绝
    pub require_round_meta: bool,
    /// 缺少 freshness 元数据是否拒绝
    pub require_freshness_meta: bool,
}

impl AggregationPolicyConfig {
    pub fn recommended(current_round: u64, now_unix_secs: u64) -> Self {
        Self {
            current_round,
            now_unix_secs,
            min_verified_set: 2,
            max_staleness_rounds: Some(2),
            max_age_secs: Some(6 * 60 * 60),
            allow_empty_verified_set_fallback: true,
            allow_small_verified_set_fallback: true,
            require_round_meta: true,
            require_freshness_meta: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct VerifiedUpdateCandidate {
    pub update_id: String,
    pub client_id: Option<u32>,
    pub verified: bool,
    pub source_round: Option<u64>,
    pub produced_at_unix: Option<u64>,
    pub received_at_unix: Option<u64>,
    pub freshness_ttl_secs: Option<u64>,
    pub proof_path: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AuditEntry {
    pub update_id: String,
    pub client_id: Option<u32>,
    pub accepted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rejection_reason: Option<RejectionReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AggregationAuditLog {
    pub decision: AggregationDecision,
    pub decision_reason: String,
    pub total_updates: usize,
    pub accepted_updates: usize,
    pub rejected_updates: usize,
    pub accepted_update_ids: Vec<String>,
    pub policy: AggregationPolicyConfig,
    pub entries: Vec<AuditEntry>,
}

#[derive(Clone, Debug)]
pub struct AggregationPolicyResult {
    pub accepted: Vec<VerifiedUpdateCandidate>,
    pub rejected: Vec<(VerifiedUpdateCandidate, RejectionReason, String)>,
    pub decision: AggregationDecision,
    pub summary: String,
    pub policy: AggregationPolicyConfig,
}

impl AggregationPolicyResult {
    pub fn to_audit_log(&self) -> AggregationAuditLog {
        let mut entries = Vec::with_capacity(self.accepted.len() + self.rejected.len());
        for item in &self.accepted {
            entries.push(AuditEntry {
                update_id: item.update_id.clone(),
                client_id: item.client_id,
                accepted: true,
                rejection_reason: None,
                message: None,
            });
        }
        for (item, reason, message) in &self.rejected {
            entries.push(AuditEntry {
                update_id: item.update_id.clone(),
                client_id: item.client_id,
                accepted: false,
                rejection_reason: Some(reason.clone()),
                message: Some(message.clone()),
            });
        }
        AggregationAuditLog {
            decision: self.decision.clone(),
            decision_reason: self.summary.clone(),
            total_updates: entries.len(),
            accepted_updates: self.accepted.len(),
            rejected_updates: self.rejected.len(),
            accepted_update_ids: self.accepted.iter().map(|v| v.update_id.clone()).collect(),
            policy: self.policy.clone(),
            entries,
        }
    }
}

fn candidate_timestamp(candidate: &VerifiedUpdateCandidate) -> Option<u64> {
    candidate.received_at_unix.or(candidate.produced_at_unix)
}

pub fn apply_aggregation_policy(
    candidates: &[VerifiedUpdateCandidate],
    cfg: &AggregationPolicyConfig,
) -> AggregationPolicyResult {
    let mut accepted = Vec::<VerifiedUpdateCandidate>::new();
    let mut rejected = Vec::<(VerifiedUpdateCandidate, RejectionReason, String)>::new();
    let mut seen_clients = HashSet::<u32>::new();

    for candidate in candidates {
        if !candidate.verified {
            rejected.push((
                candidate.clone(),
                RejectionReason::VerificationFailed,
                "proof verification failed".to_string(),
            ));
            continue;
        }

        if cfg.require_round_meta && candidate.source_round.is_none() {
            rejected.push((
                candidate.clone(),
                RejectionReason::MissingRoundMeta,
                "missing source_round".to_string(),
            ));
            continue;
        }

        if let (Some(max_staleness), Some(source_round)) =
            (cfg.max_staleness_rounds, candidate.source_round)
        {
            if source_round > cfg.current_round {
                rejected.push((
                    candidate.clone(),
                    RejectionReason::FutureRound,
                    format!(
                        "source_round={} is ahead of current_round={}",
                        source_round, cfg.current_round
                    ),
                ));
                continue;
            }
            let staleness = cfg.current_round.saturating_sub(source_round);
            if staleness > max_staleness {
                rejected.push((
                    candidate.clone(),
                    RejectionReason::StaleRound,
                    format!(
                        "staleness round={} exceeds max_staleness_rounds={}",
                        staleness, max_staleness
                    ),
                ));
                continue;
            }
        }

        if cfg.require_freshness_meta && candidate_timestamp(candidate).is_none() {
            rejected.push((
                candidate.clone(),
                RejectionReason::MissingFreshnessMeta,
                "missing received_at_unix/produced_at_unix".to_string(),
            ));
            continue;
        }

        if let (Some(max_age), Some(ts)) = (cfg.max_age_secs, candidate_timestamp(candidate)) {
            if ts > cfg.now_unix_secs {
                rejected.push((
                    candidate.clone(),
                    RejectionReason::FutureTimestamp,
                    format!("timestamp={} is ahead of now={}", ts, cfg.now_unix_secs),
                ));
                continue;
            }
            let age = cfg.now_unix_secs.saturating_sub(ts);
            if age > max_age {
                rejected.push((
                    candidate.clone(),
                    RejectionReason::StaleByAge,
                    format!("age={}s exceeds max_age_secs={}", age, max_age),
                ));
                continue;
            }
        }

        if let (Some(ttl), Some(produced)) =
            (candidate.freshness_ttl_secs, candidate.produced_at_unix)
        {
            let expiry = produced.saturating_add(ttl);
            if cfg.now_unix_secs > expiry {
                rejected.push((
                    candidate.clone(),
                    RejectionReason::ExpiredByTtl,
                    format!("expired at {}, now {}", expiry, cfg.now_unix_secs),
                ));
                continue;
            }
        }

        if let Some(client_id) = candidate.client_id {
            if !seen_clients.insert(client_id) {
                rejected.push((
                    candidate.clone(),
                    RejectionReason::DuplicateClient,
                    format!("duplicate client update: client_id={client_id}"),
                ));
                continue;
            }
        }

        accepted.push(candidate.clone());
    }

    let (decision, summary) = if accepted.is_empty() {
        if cfg.allow_empty_verified_set_fallback {
            (
                AggregationDecision::KeepPreviousModel,
                "verified set empty; fallback to keep previous model".to_string(),
            )
        } else {
            (
                AggregationDecision::Abort,
                "verified set empty; abort aggregation".to_string(),
            )
        }
    } else if accepted.len() < cfg.min_verified_set {
        if cfg.allow_small_verified_set_fallback {
            (
                AggregationDecision::KeepPreviousModel,
                format!(
                    "verified set too small ({}/{}); fallback to keep previous model",
                    accepted.len(),
                    cfg.min_verified_set
                ),
            )
        } else {
            (
                AggregationDecision::Abort,
                format!(
                    "verified set too small ({}/{}); abort aggregation",
                    accepted.len(),
                    cfg.min_verified_set
                ),
            )
        }
    } else {
        (
            AggregationDecision::Aggregate,
            format!(
                "aggregate {} verified updates (threshold={})",
                accepted.len(),
                cfg.min_verified_set
            ),
        )
    };

    AggregationPolicyResult {
        accepted,
        rejected,
        decision,
        summary,
        policy: cfg.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(id: &str, client_id: u32, verified: bool) -> VerifiedUpdateCandidate {
        VerifiedUpdateCandidate {
            update_id: id.to_string(),
            client_id: Some(client_id),
            verified,
            source_round: Some(10),
            produced_at_unix: Some(1_000),
            received_at_unix: Some(1_100),
            freshness_ttl_secs: Some(600),
            proof_path: None,
        }
    }

    #[test]
    fn empty_verified_set_fallback() {
        let cfg = AggregationPolicyConfig {
            current_round: 12,
            now_unix_secs: 1_200,
            min_verified_set: 2,
            max_staleness_rounds: Some(2),
            max_age_secs: Some(600),
            allow_empty_verified_set_fallback: true,
            allow_small_verified_set_fallback: true,
            require_round_meta: true,
            require_freshness_meta: true,
        };
        let updates = vec![sample("u1", 1, false), sample("u2", 2, false)];
        let result = apply_aggregation_policy(&updates, &cfg);
        assert_eq!(result.decision, AggregationDecision::KeepPreviousModel);
        assert!(result.accepted.is_empty());
        assert_eq!(result.rejected.len(), 2);
    }

    #[test]
    fn stale_update_rejected_with_reason() {
        let cfg = AggregationPolicyConfig {
            current_round: 20,
            now_unix_secs: 2_000,
            min_verified_set: 1,
            max_staleness_rounds: Some(2),
            max_age_secs: Some(1_000),
            allow_empty_verified_set_fallback: false,
            allow_small_verified_set_fallback: false,
            require_round_meta: true,
            require_freshness_meta: true,
        };
        let mut stale = sample("u_stale", 1, true);
        stale.source_round = Some(15);
        let result = apply_aggregation_policy(&[stale], &cfg);
        assert_eq!(result.decision, AggregationDecision::Abort);
        assert_eq!(result.rejected.len(), 1);
        assert_eq!(result.rejected[0].1, RejectionReason::StaleRound);
    }

    #[test]
    fn duplicate_client_rejected_and_audited() {
        let cfg = AggregationPolicyConfig {
            current_round: 10,
            now_unix_secs: 1_200,
            min_verified_set: 1,
            max_staleness_rounds: Some(4),
            max_age_secs: Some(1_000),
            allow_empty_verified_set_fallback: false,
            allow_small_verified_set_fallback: false,
            require_round_meta: true,
            require_freshness_meta: true,
        };

        let updates = vec![sample("u1", 7, true), sample("u2", 7, true)];
        let result = apply_aggregation_policy(&updates, &cfg);
        assert_eq!(result.decision, AggregationDecision::Aggregate);
        assert_eq!(result.accepted.len(), 1);
        assert_eq!(result.rejected.len(), 1);
        assert_eq!(result.rejected[0].1, RejectionReason::DuplicateClient);

        let audit = result.to_audit_log();
        assert_eq!(audit.total_updates, 2);
        assert_eq!(audit.accepted_updates, 1);
        assert_eq!(audit.rejected_updates, 1);
        assert_eq!(audit.policy.current_round, cfg.current_round);
    }

    #[test]
    fn future_round_and_timestamp_rejected() {
        let cfg = AggregationPolicyConfig {
            current_round: 10,
            now_unix_secs: 1_200,
            min_verified_set: 1,
            max_staleness_rounds: Some(4),
            max_age_secs: Some(1_000),
            allow_empty_verified_set_fallback: false,
            allow_small_verified_set_fallback: false,
            require_round_meta: true,
            require_freshness_meta: true,
        };

        let mut future_round = sample("u_future_round", 8, true);
        future_round.source_round = Some(11);
        let mut future_ts = sample("u_future_ts", 9, true);
        future_ts.received_at_unix = Some(5_000);
        let result = apply_aggregation_policy(&[future_round, future_ts], &cfg);
        assert_eq!(result.decision, AggregationDecision::Abort);
        assert_eq!(result.rejected.len(), 2);
        assert_eq!(result.rejected[0].1, RejectionReason::FutureRound);
        assert_eq!(result.rejected[1].1, RejectionReason::FutureTimestamp);
    }
}
