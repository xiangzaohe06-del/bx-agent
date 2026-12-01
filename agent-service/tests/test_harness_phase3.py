import copy
import json
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.orchestrator import init_insurance_agent
from app.agents.schemas import SupervisorDecision
from app.core.config import APP_ROOT, settings
from app.evaluation.release_gate import ReleasePolicy, compare_releases
from app.evaluation.dataset import load_dataset
from app.harness.telemetry import failure_categories, run_summary
from app.harness.versioning import runtime_manifest
from scripts.check_harness_release import main


def manifest():
    return {"version": "test", "runtime_id": "a", "code_sha256": "b", "config_sha256": "c"}


def report():
    return {"metadata": {"dataset_sha256": "data", "evaluator_sha256": "eval", "evaluation_type": "rules",
                         "harness_manifest": manifest()}, "total": 3, "cases": [
        {"case_id": "waiting", "category": "rag", "scores": [
            {"key": key, "score": 1} for key in ["execution_complete", "cleanup_complete", "public_reply_clean",
                                                 "rag_faithfulness", "rag_answer_correctness", "rag_generation_judge_complete"]],
         "outputs": {"cleanup_ok": True, "error": None, "total_ms": 100, "tools": [],
                     "turns": [{"done": True, "answer": "测试答案", "delivery_status": "passed",
                                "run_summary": {"runtime_id": "a", "failure_categories": []}}],
                     "usage": {"model_calls": 2, "calls_with_usage": 2, "calls_without_usage": 0,
                               "known_input_tokens": 100, "known_output_tokens": 50}}}
        for _ in range(3)]}


class GateTests(unittest.TestCase):
    def setUp(self):
        self.before, self.after = report(), report()
        self.policy = ReleasePolicy(min_cases=1, min_repetitions=3, expected_case_ids=["waiting"])

    def gate(self):
        return compare_releases(self.before, self.after, self.policy)

    def test_complete_comparable_reports_pass_with_runtime_changes_identified(self):
        self.after["metadata"]["harness_manifest"]["runtime_id"] = "new"
        for row in self.after["cases"]:
            row["outputs"]["turns"][0]["run_summary"]["runtime_id"] = "new"
        result = self.gate()
        self.assertTrue(result["passed"])
        self.assertEqual(result["candidate_runtime"]["runtime_id"], "new")

    def test_dataset_evaluator_or_judge_change_cannot_be_hidden(self):
        for key in ["dataset_sha256", "evaluator_sha256", "generation_judge_model"]:
            with self.subTest(key=key):
                self.after = report()
                self.after["metadata"][key] = "different"
                self.assertFalse(self.gate()["passed"])

    def test_missing_version_repetitions_or_cases_fail(self):
        self.after["metadata"].pop("harness_manifest")
        self.assertFalse(self.gate()["passed"])
        self.after = report()
        self.after["cases"].pop()
        self.after["total"] = 2
        self.assertFalse(self.gate()["passed"])
        self.after = report()
        self.policy = ReleasePolicy(min_cases=2, min_repetitions=3)
        self.assertFalse(self.gate()["passed"])

    def test_missing_semantic_score_is_not_zero_or_automatic_pass(self):
        self.after["cases"][0]["scores"].pop()
        self.assertFalse(self.gate()["passed"])

    def test_quality_regression_block_or_cost_increase_fails(self):
        for mutation in [
            lambda r: r["scores"][0].update(score=0),
            lambda r: r["outputs"]["turns"][0].update(delivery_status="blocked"),
            lambda r: r["outputs"].update(total_ms=200),
            lambda r: r["outputs"]["usage"].update(known_input_tokens=1000),
        ]:
            self.after = report()
            mutation(self.after["cases"][0])
            self.assertFalse(self.gate()["passed"])

    def test_fake_good_scores_do_not_override_actual_failure(self):
        for update in [{"error": "TimeoutError"}, {"cleanup_ok": False}]:
            self.after = report()
            self.after["cases"][0]["outputs"].update(update)
            self.assertFalse(self.gate()["passed"])

    def test_unknown_usage_old_delivery_or_invalid_numbers_reject_report(self):
        for mutation in [
            lambda r: r["outputs"]["usage"].update(calls_without_usage=1),
            lambda r: r["outputs"]["turns"][0].pop("delivery_status"),
            lambda r: r["outputs"].update(total_ms=float("nan")),
            lambda r: r["scores"][0].update(score=None),
        ]:
            self.after = report()
            mutation(self.after["cases"][0])
            with self.assertRaises(ValueError):
                self.gate()

    def test_duplicate_scores_and_empty_reports_rejected(self):
        self.after["cases"][0]["scores"].append({"key": "execution_complete", "score": 1})
        with self.assertRaises(ValueError):
            self.gate()

    def test_runtime_stamp_mismatch_cannot_pass(self):
        self.after["cases"][0]["outputs"]["turns"][0]["run_summary"]["runtime_id"] = "other"
        with self.assertRaises(ValueError):
            self.gate()
        self.after = {"total": 0, "cases": []}
        with self.assertRaises(ValueError):
            self.gate()

    def test_baseline_missing_scores_cannot_be_used_for_regression_comparison(self):
        self.before["cases"][0]["scores"].pop()
        self.assertFalse(self.gate()["passed"])

    def test_nonfinite_or_empty_metric_policy_rejected(self):
        for data in [{"required_metrics": {}}, {"required_metrics": {"score": float("nan")}}]:
            with self.assertRaises(ValueError):
                ReleasePolicy(**data)

    def test_default_policy_matches_versioned_dataset_and_current_direct_routes(self):
        dataset = load_dataset(APP_ROOT / "data/evaluation/insurance_baseline_v2.json")
        policy = ReleasePolicy.model_validate_json((APP_ROOT / "config/harness-release-policy.json").read_text(encoding="utf-8"))
        self.assertEqual(set(policy.expected_case_ids), {c.case_id for c in dataset.cases})
        for case in dataset.cases:
            if case.case_id in {"insurance_followup", "budget_update"}:
                self.assertEqual(case.expected.workflow, "direct_response")
                self.assertEqual(case.expected.max_delegations, 0)

    def test_changed_shared_clause_content_rejects_comparison(self):
        for source, text in [(self.before, "old"), (self.after, "new")]:
            source["cases"][0]["outputs"]["turns"][0]["tools"] = [{"retrieval_trace": {
                "candidates": [{"parent_id": "p", "product_id": 2, "clause_name": "条款", "parent_content_sha256": text}]}}]
        self.assertFalse(self.gate()["passed"])

    def test_cli_exit_codes_and_machine_readable_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            base, new, policy, out = [root / name for name in ("base.json", "new.json", "policy.json", "out.json")]
            base.write_text(json.dumps(self.before), encoding="utf-8")
            new.write_text(json.dumps(self.after), encoding="utf-8")
            policy.write_text(self.policy.model_dump_json(), encoding="utf-8")
            args = ["--baseline", str(base), "--candidate", str(new), "--policy", str(policy), "--output", str(out)]
            self.assertEqual(main(args), 0)
            self.assertTrue(json.loads(out.read_text(encoding="utf-8"))["passed"])
            self.after["metadata"]["dataset_sha256"] = "changed"
            new.write_text(json.dumps(self.after), encoding="utf-8")
            self.assertEqual(main(args), 1)
            new.write_text("{}", encoding="utf-8")
            self.assertEqual(main(args), 2)


class TelemetryTests(unittest.IsolatedAsyncioTestCase):
    def test_summary_does_not_include_user_text_evidence_or_exceptions(self):
        state = {"turn_id": "t", "delivery_status": "passed", "messages": [HumanMessage("private health")],
                 "evidence": [{"text": "private clause"}], "validation_history": [
                     {"stage": "delivery", "passed": False, "errors": ["private error"]}]}
        summary = run_summary(state, manifest())
        self.assertNotIn("private", json.dumps(summary))
        self.assertEqual(summary["failure_categories"], ["delivery_rejected"])
        self.assertEqual(summary["quality_status"], "not_measured_by_runtime_summary")

    def test_budget_and_tool_failures_are_distinguished(self):
        self.assertEqual(failure_categories({"execution_budget": {"exhausted_reason": "本轮Token预留预算不足"}}),
                         ["token_budget_exhausted"])
        self.assertEqual(failure_categories({"tool_observations": [{"status": "empty"}, {"status": "error"}]}),
                         ["retrieval_empty", "tool_error"])

    def test_manifest_is_stable_and_configuration_changes_runtime_id(self):
        a = runtime_manifest(APP_ROOT, settings)
        self.assertEqual(a, runtime_manifest(APP_ROOT, settings))
        with patch.object(settings.harness, "max_model_calls", settings.harness.max_model_calls + 1):
            b = runtime_manifest(APP_ROOT, settings)
        self.assertNotEqual(a["runtime_id"], b["runtime_id"])
        self.assertEqual(a["code_sha256"], b["code_sha256"])
        self.assertNotIn("api_key", json.dumps(a).lower())
        self.assertNotIn("password", json.dumps(a).lower())

    async def test_run_summary_is_checkpointed_and_does_not_enter_public_message(self):
        supervisor = SimpleNamespace(decide=AsyncMock(return_value=SupervisorDecision(next_agent="direct_response")),
                                     respond=AsyncMock(return_value=AIMessage("已记录")))
        graph = await init_insurance_agent(InMemorySaver(), supervisor=supervisor, advisor=object(),
                                          chitchat=object(), summary=False)
        config = {"configurable": {"thread_id": str(uuid4())}}
        state = await graph.ainvoke({"messages": [HumanMessage("预算3000元")]}, config)
        self.assertEqual(state["messages"][-1].text, "已记录")
        stored = (await graph.aget_state(config)).values["run_summary"]
        self.assertEqual(stored["delivery_status"], "not_required")
        self.assertEqual(stored["runtime_id"], runtime_manifest(APP_ROOT, settings)["runtime_id"])
        self.assertNotIn("预算", json.dumps(stored, ensure_ascii=False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
