"""按观察到的失败分类；不把执行成功当作业务正确，也不记录用户原文。"""

from collections import Counter


def failure_categories(state):
    categories = set()
    budget = state.get("execution_budget", {})
    reason = budget.get("exhausted_reason", "")
    if reason:
        if "重复" in reason:
            categories.add("repeated_tool_call")
        elif "契约" in reason or "目标范围" in reason:
            categories.add("tool_policy_violation")
        elif "时间" in reason:
            categories.add("time_budget_exhausted")
        elif "Token" in reason:
            categories.add("token_budget_exhausted")
        else:
            categories.add("call_budget_exhausted")
    for observation in state.get("tool_observations", []):
        if observation.get("status") == "error":
            categories.add("tool_error")
        elif observation.get("status") == "empty":
            categories.add("retrieval_empty")
    for worker in state.get("worker_results", []):
        if worker.get("status") == "failed":
            categories.add("worker_failed")
    for stage in state.get("validation_history", []):
        if stage.get("passed") is False:
            if "交付校验暂时不可用" in stage.get("errors", []):
                categories.add("verifier_unavailable")
            elif stage.get("stage") == "worker":
                categories.add("worker_evidence_rejected")
            else:
                categories.add("delivery_rejected")
    if state.get("fact_issues"):
        categories.add("facts_need_confirmation")
    if state.get("delivery_status") == "blocked" and not categories:
        categories.add("unclassified_block")
    return sorted(categories)


def run_summary(state, manifest):
    history = state.get("validation_history", [])
    budget = state.get("execution_budget", {})
    # 固定字段白名单，不能把原文、引文、健康情况或第三方异常正文写入汇总日志。
    return {
        "schema_version": 1, "turn_id": state.get("turn_id"),
        "harness_version": manifest["version"], "runtime_id": manifest["runtime_id"],
        "delivery_status": state.get("delivery_status", "unknown"),
        "quality_status": "not_measured_by_runtime_summary",
        "failure_categories": failure_categories(state),
        "validation_failures": sum(item.get("passed") is False for item in history),
        "repair_count": state.get("verification_repair_count", 0),
        "tool_outcomes": dict(Counter(o.get("status", "unknown") for o in state.get("tool_observations", []))),
        "model_calls": budget.get("model_calls", 0), "tool_calls": budget.get("tool_calls", 0),
        "charged_tokens": budget.get("charged_tokens", 0),
        "known_usage_calls": budget.get("known_usage_calls", 0),
        "unknown_usage_calls": budget.get("unknown_usage_calls", 0),
    }
