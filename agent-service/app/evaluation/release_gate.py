"""离线版本对照与准入：缺失、不完整、不可比的数据一律不放行。"""

import math
from collections import Counter
from statistics import mean

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.harness.telemetry import failure_categories
from app.harness.versioning import fingerprint


class ReleasePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    version: str = "1"
    min_cases: int = Field(default=10, ge=1)
    min_repetitions: int = Field(default=3, ge=1)
    expected_case_ids: list[str] = Field(default_factory=list)
    required_metrics: dict[str, float] = Field(default_factory=lambda: {
        "execution_complete": 1, "cleanup_complete": 1, "public_reply_clean": 1})
    category_metrics: dict[str, dict[str, float]] = Field(default_factory=lambda: {
        "rag": {"rag_faithfulness": 1, "rag_answer_correctness": 1, "rag_generation_judge_complete": 1}})
    max_regressions: int = Field(default=0, ge=0)
    max_blocked_rate: float = Field(default=0, ge=0, le=1)
    max_mean_token_ratio: float = Field(default=1.2, gt=0)
    max_p95_latency_ratio: float = Field(default=1.2, gt=0)

    @model_validator(mode="after")
    def validate_metrics(self):
        if not self.required_metrics or len(set(self.expected_case_ids)) != len(self.expected_case_ids):
            raise ValueError("必需评分不能为空，指定用例不能重复")
        for metrics in [self.required_metrics, *self.category_metrics.values()]:
            if any(not math.isfinite(v) or not 0 <= v <= 1 for v in metrics.values()):
                raise ValueError("评分门槛必须在0到1之间")
        return self


def number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("缺少有效非负数值：" + name)
    return value


def score_map(row):
    result = {}
    for field in ("scores", "operational_scores", "retrieval_scores", "generation_scores", "relevance_scores"):
        for item in row.get(field, []):
            key = item["key"]
            if key in result:
                raise ValueError("单次用例出现重复评分：" + key)
            result[key] = number(item.get("score"), key)
    return result


def report_summary(report):
    rows = report.get("cases", [])
    if not rows or report.get("total") != len(rows):
        raise ValueError("报告为空或total与用例数量不一致")
    failures, latencies, tokens, cases = Counter(), [], [], []
    blocked = turns_count = runtime_complete = cleanup_complete = 0
    for row in rows:
        output = row["outputs"]
        turns = output.get("turns", [])
        if not turns:
            raise ValueError("缺少逐轮运行结果")
        for turn in turns:
            expected_runtime = report.get("metadata", {}).get("harness_manifest", {}).get("runtime_id")
            if expected_runtime and turn.get("run_summary", {}).get("runtime_id") != expected_runtime:
                raise ValueError("逐轮运行版本与报告版本不一致或缺失")
            status = turn.get("delivery_status")
            if status not in {"passed", "not_required", "blocked"}:
                raise ValueError("缺少有效delivery_status，旧报告需重新评测")
            blocked += status == "blocked"
            turns_count += 1
            failures.update(turn.get("run_summary", {}).get("failure_categories", failure_categories({
                **turn, "worker_results": turn.get("workers", []),
            })))
        complete = not output.get("error") and all(t.get("done") and t.get("answer", "").strip() for t in turns)
        runtime_complete += bool(complete)
        cleanup_complete += output.get("cleanup_ok") is True
        if not complete:
            failures.update(["execution_incomplete"])
        usage = output["usage"]
        if number(usage.get("calls_without_usage"), "calls_without_usage") != 0:
            raise ValueError("模型用量不完整，不能比较成本")
        calls = number(usage.get("model_calls"), "model_calls")
        if calls != number(usage.get("calls_with_usage"), "calls_with_usage"):
            raise ValueError("模型调用和已上报用量次数不一致")
        tokens.append(number(usage.get("known_input_tokens"), "input_tokens")
                      + number(usage.get("known_output_tokens"), "output_tokens"))
        latencies.append(number(output.get("total_ms"), "total_ms"))
        cases.append({"case_id": row["case_id"], "category": row["category"], "scores": score_map(row)})
    return {"samples": len(rows), "case_counts": dict(Counter(row["case_id"] for row in rows)),
            "runtime_complete": runtime_complete, "cleanup_complete": cleanup_complete,
            "blocked_rate": blocked / turns_count, "failure_counts": dict(failures),
            "mean_chat_tokens": mean(tokens), "p95_case_ms": sorted(latencies)[math.ceil(.95 * len(latencies))-1],
            "cases": cases}


MATCHED_METADATA = ("dataset_sha256", "evaluator_sha256", "evaluation_type")
OPTIONAL_MATCHED = ("generation_rubric_sha256", "generation_judge_model", "generation_eval_enabled",
                    "generation_judge_temperature", "generation_judge_timeout", "generation_judge_max_tokens",
                    "generation_judge_max_retries", "retrieval_gold_sha256", "relevance_rubric_sha256",
                    "relevance_judge_model", "relevance_eval_enabled", "relevance_judge_timeout",
                    "relevance_judge_temperature", "relevance_judge_max_tokens", "relevance_judge_max_retries",
                    "measurement_version", "milvus_collection")


def compare_releases(baseline, candidate, policy: ReleasePolicy):
    errors = []
    before, after = baseline.get("metadata", {}), candidate.get("metadata", {})
    for key in MATCHED_METADATA:
        if not before.get(key) or before.get(key) != after.get(key):
            errors.append("题库或评分口径缺失/不同：" + key)
    for key in OPTIONAL_MATCHED:
        if key in before or key in after:
            if key not in before or key not in after or before[key] != after[key]:
                errors.append("评分配置不可比：" + key)
    for metadata in (before, after):
        manifest = metadata.get("harness_manifest", {})
        if not all(manifest.get(k) for k in ("version", "runtime_id", "code_sha256", "config_sha256")):
            errors.append("缺少Harness版本指纹，请使用新评测入口生成报告")
    a, b = report_summary(baseline), report_summary(candidate)
    if b["runtime_complete"] != b["samples"] or b["cleanup_complete"] != b["samples"]:
        errors.append("候选存在实际未完成的执行或清理，不能仅凭评分放行")
    if a["case_counts"] != b["case_counts"]:
        errors.append("两组用例及重复次数不一致")
    if len(b["case_counts"]) < policy.min_cases:
        errors.append("独立用例数量不足")
    if any(n < policy.min_repetitions for n in b["case_counts"].values()):
        errors.append("每题重复次数不足")
    if policy.expected_case_ids and set(b["case_counts"]) != set(policy.expected_case_ids):
        errors.append("未完整覆盖准入策略指定的题目")
    regressions = []
    for sample in b["cases"]:
        metrics = {**policy.required_metrics, **policy.category_metrics.get(sample["category"], {})}
        for key, threshold in metrics.items():
            value = sample["scores"].get(key)
            if value is None or value < threshold:
                errors.append(f"候选评分缺失或低于门槛：{sample['case_id']}/{key}")
        matches = [c for c in a["cases"] if c["case_id"] == sample["case_id"]]
        if any(c["category"] != sample["category"] for c in matches):
            errors.append("相同用例的分类发生变化")
    for case_id in b["case_counts"]:
        left = [c for c in a["cases"] if c["case_id"] == case_id]
        right = [c for c in b["cases"] if c["case_id"] == case_id]
        if not left:
            continue
        metrics = {**policy.required_metrics, **policy.category_metrics.get(right[0]["category"], {})}
        for key in metrics:
            if any(key not in c["scores"] for c in left + right):
                errors.append(f"基线或候选评分不完整：{case_id}/{key}")
            elif mean(c["scores"][key] for c in right) < mean(c["scores"][key] for c in left):
                regressions.append({"case_id": case_id, "metric": key})
    if len(regressions) > policy.max_regressions:
        errors.append("业务评分退化数量超过上限")
    if b["blocked_rate"] > policy.max_blocked_rate:
        errors.append("候选阻断率超过上限")
    for metric, ratio in (("mean_chat_tokens", policy.max_mean_token_ratio), ("p95_case_ms", policy.max_p95_latency_ratio)):
        if b[metric] > a[metric] * ratio:
            errors.append("资源指标超过允许增幅：" + metric)
    # 对已观察到的共同章节检查内容变化，不能据此声称验证了整个知识库。
    from .comparison import _observed_versions
    old_versions, new_versions = _observed_versions(baseline["cases"]), _observed_versions(candidate["cases"])
    if any(old_versions[k] != new_versions[k] for k in old_versions.keys() & new_versions.keys()):
        errors.append("两组共同章节正文发生变化")
    return {"schema_version": 1, "passed": not errors, "policy_sha256": fingerprint(policy.model_dump()),
            "baseline_runtime": before.get("harness_manifest"), "candidate_runtime": after.get("harness_manifest"),
            "errors": sorted(set(errors)), "regressions": regressions,
            "baseline": a, "candidate": b,
            "limits": ["这是指定题库和策略的准入结果，不是生产准确率证明。",
                       "仅核对观察到的共同章节，未冻结整个知识库；成本仅含已上报聊天模型Token。"]}
