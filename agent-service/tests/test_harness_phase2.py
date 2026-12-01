import asyncio
import copy
import pathlib
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.orchestrator import init_insurance_agent
from app.agents.schemas import SupervisorDecision, WorkerResult
from app.core.config import settings
from app.harness.budget import BudgetCallback, BudgetExceeded, BudgetLimits, ExecutionBudget, BUDGET_REPLY, budget_scope
from app.harness.contracts import build_contract, route_contract, check_contract
from app.harness.evidence import evidence_scope, tool_execution, register_clauses
from app.harness.facts import update_profile
from app.harness.validation import GroundingReview


def user(text, id=None):
    return HumanMessage(text, id=id or str(uuid4()))


class UserFactsTests(unittest.TestCase):
    def update(self, profile, text, turn="turn"):
        return update_profile(profile, [user(text)], turn)

    def test_correction_overwrites_only_budget_preserving_age_and_health_negation(self):
        profile, _, _ = self.update(None, "我30岁，每年预算5000元，我没有高血压，为自己买保险")
        updated, changes, issues = self.update(profile, "预算改成3000元，其他不变", "turn2")
        budget = updated["consultation"]["budget"]
        self.assertEqual((budget["value"], budget["period"], budget["source_turn_id"]), (3000, "year", "turn2"))
        self.assertEqual(updated["subjects"]["self"]["age"]["value"], 30)
        self.assertIn("没有高血压", updated["subjects"]["self"]["health_高血压"]["value"])
        self.assertEqual(profile["consultation"]["budget"]["value"], 5000)
        self.assertEqual([c["field"] for c in changes], ["budget"])
        self.assertEqual(issues, [])

    def test_insured_person_switch_does_not_transfer_age_or_health(self):
        profile, _, _ = self.update(None, "我30岁，我没有糖尿病，每年预算5000元")
        profile, _, _ = self.update(profile, "保障对象改成母亲，母亲55岁，母亲有糖尿病")
        self.assertEqual(profile["active_subject"], "mother")
        self.assertEqual(profile["subjects"]["self"]["age"]["value"], 30)
        self.assertEqual(profile["subjects"]["mother"]["age"]["value"], 55)
        self.assertEqual(profile["consultation"]["budget"]["value"], 5000)
        self.assertIn("没有糖尿病", profile["subjects"]["self"]["health_糖尿病"]["value"])
        self.assertNotIn("没有", profile["subjects"]["mother"]["health_糖尿病"]["value"])

    def test_hypothetical_advice_and_summary_cannot_be_confirmed_facts(self):
        messages = [AIMessage("建议预算8000元"), HumanMessage("预算9000元", additional_kwargs={"context_summary": True}),
                    user("如果预算3000元呢？")]
        profile, changes, issues = update_profile(None, messages, "turn")
        self.assertNotIn("budget", profile["consultation"])
        self.assertEqual(changes, [])
        self.assertTrue(issues)
        self.assertFalse(profile["pending"][0]["confirmed"])
        profile, _, _ = self.update(profile, "预算确定为5000元")
        self.assertEqual(profile["consultation"]["budget"]["value"], 5000)
        self.assertEqual(profile["pending"], [])

    def test_units_caps_and_explicit_correction_are_preserved(self):
        profile, _, _ = self.update(None, "每月预算不超过0.5万元")
        self.assertEqual(profile["consultation"]["budget"]["value"], 5000)
        self.assertEqual(profile["consultation"]["budget"]["period"], "month")
        self.assertEqual(profile["consultation"]["budget"]["constraint"], "max")
        profile, _, issues = self.update(profile, "预算不是3000元，改成4000元")
        self.assertEqual(profile["consultation"]["budget"]["value"], 4000)
        self.assertEqual(issues, [])

    def test_ambiguous_ranges_do_not_overwrite_and_budget_can_be_cleared(self):
        profile, _, _ = self.update(None, "我30岁，预算3000元，保障至70岁")
        profile, _, issues = self.update(profile, "预算3000到5000元，年龄30到35岁")
        self.assertEqual(profile["consultation"]["budget"]["value"], 3000)
        self.assertEqual(profile["subjects"]["self"]["age"]["value"], 30)
        self.assertTrue(issues)
        self.assertEqual(profile["consultation"]["coverage_term"]["value"], "保障至70岁")
        profile, changes, _ = self.update(profile, "预算还没定")
        self.assertNotIn("budget", profile["consultation"])
        self.assertEqual(changes[-1]["value"], None)

    def test_old_sessions_migrate_original_user_messages_with_provenance(self):
        profile, changes, _ = update_profile(None, [user("我30岁，预算3000元", "old"), AIMessage("建议预算8000"),
                                                   user("预算改成5000元", "new")], "current")
        self.assertEqual(profile["subjects"]["self"]["age"]["source_message_id"], "old")
        self.assertIsNone(profile["subjects"]["self"]["age"]["source_turn_id"])
        self.assertEqual(profile["consultation"]["budget"]["source_message_id"], "new")
        self.assertEqual([c["field"] for c in changes], ["budget"])

    def test_age_qualifiers_and_foreign_currency_are_not_silently_normalized(self):
        profile, _, issues = self.update(None, "我不到30岁，预算3000美元")
        self.assertEqual(profile["subjects"], {})
        self.assertNotIn("budget", profile["consultation"])
        self.assertEqual(len(issues), 2)


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.contract = build_contract("预算改成3000元，同时查产品ID2的等待期和宽限期", "turn",
                                       [{"field": "budget"}], [])
        self.evidence = [{"evidence_id": "e", "turn_id": "turn", "product_id": 2, "kind": "clause"}]
        self.raw = {"all_claims_checked": True, "answers_question": True, "no_business_claims": False,
                    "claims": [], "issues": [], "requirements": [
                        {"requirement_id": r["id"], "verdict": "satisfied", "evidence_ids": ["e"], "reason": "已回答"}
                        for r in self.contract["requirements"]]}

    def check(self, raw=None, evidence=None):
        return check_contract(self.contract, GroundingReview.model_validate(raw or self.raw),
                              self.evidence if evidence is None else evidence, "turn")

    def test_fact_update_and_two_clause_questions_survive_routing(self):
        routed = route_contract(self.contract, "recommendation_plan")
        self.assertEqual([r["kind"] for r in routed["requirements"]], ["facts_update", "clause_lookup", "clause_lookup"])
        self.assertEqual(routed["target_product_ids"], [2])
        self.assertIn("retrieve_insurance_clause", routed["allowed_tools"])
        self.assertEqual(self.contract["route"], "pending")
        self.assertEqual(self.check(), [])

    def test_omitted_duplicate_or_unconfirmed_requirement_is_rejected(self):
        for reports in [self.raw["requirements"][:-1], [self.raw["requirements"][0]] * 3]:
            self.assertTrue(self.check({**self.raw, "requirements": reports}))
        raw = copy.deepcopy(self.raw)
        raw["requirements"][-1]["verdict"] = "unconfirmed"
        self.assertTrue(self.check(raw))

    def test_wrong_product_catalog_instead_of_clause_and_previous_turn_fail(self):
        for update in [{"product_id": 3}, {"kind": "catalog"}, {"turn_id": "old"}]:
            self.assertTrue(self.check(evidence=[{**self.evidence[0], **update}]))

    def test_necessary_clarification_is_allowed_without_business_claims(self):
        raw = copy.deepcopy(self.raw)
        raw["no_business_claims"] = True
        for item in raw["requirements"]:
            item["verdict"] = "needs_user_input"
            item["evidence_ids"] = []
        self.assertEqual(self.check(raw), [])

    def test_empty_result_requires_actual_successful_empty_tool_not_failure(self):
        contract = build_contract("查产品ID2等待期", "turn", [], [])
        raw = {**self.raw, "no_business_claims": True, "requirements": [
            {"requirement_id": "clause_1", "verdict": "no_results", "evidence_ids": [], "reason": "本次检索为空"}]}
        review = GroundingReview.model_validate(raw)
        observation = {"turn_id": "turn", "tool": "retrieve_insurance_clause", "status": "empty",
                       "arguments": {"product_id": 2}}
        self.assertEqual(check_contract(contract, review, [], "turn", [observation]), [])
        self.assertTrue(check_contract(contract, review, [], "turn", [{**observation, "status": "error"}]))

    def test_explicit_no_lookup_does_not_force_clause_tool(self):
        contract = build_contract("预算改成3000元，不要查询条款，也不推荐", "turn", [{"field": "budget"}], [])
        self.assertFalse(contract["requires_clause_evidence"])
        self.assertEqual([r["kind"] for r in contract["requirements"]], ["facts_update"])


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_limit_prevents_actual_execution_and_unknown_usage_is_charged(self):
        budget = ExecutionBudget(BudgetLimits(model_calls=1))
        model = FakeListChatModel(responses=["回答"], callbacks=[BudgetCallback()])
        with budget_scope(budget):
            await model.ainvoke("问题")
            with patch.object(FakeListChatModel, "_agenerate", new_callable=AsyncMock) as generate:
                with self.assertRaises(BudgetExceeded):
                    await model.ainvoke("再次提问")
                generate.assert_not_awaited()
        snapshot = budget.snapshot()
        self.assertEqual(snapshot["model_calls"], 1)
        self.assertEqual(snapshot["unknown_usage_calls"], 1)
        self.assertGreater(snapshot["charged_tokens"], 0)

    def test_reported_usage_reconciles_reservation_and_failures_keep_reservation(self):
        budget = ExecutionBudget(BudgetLimits())
        messages = [[user("问题")]]
        budget.start_model("a", messages, {"max_tokens": 100})
        budget.finish_model("a", {"input_tokens": 20, "output_tokens": 10})
        self.assertEqual(budget.charged_tokens, 30)
        budget.start_model("b", messages, {"max_tokens": 100})
        budget.finish_model("b")
        budget.finish_model("b")  # 重复回调不重复计费。
        self.assertEqual(budget.known_usage_calls, 1)
        self.assertEqual(budget.unknown_usage_calls, 1)
        self.assertGreater(budget.charged_tokens, 130)

    def test_inflight_reservations_cannot_overbook_token_limit(self):
        budget = ExecutionBudget(BudgetLimits(tokens=1000))
        budget.start_model("a", [[user("a")]], {"max_tokens": 500})
        with self.assertRaises(BudgetExceeded):
            budget.start_model("b", [[user("b")]], {"max_tokens": 500})
        self.assertEqual(budget.model_calls, 1)

    def test_tool_limit_permission_and_normalized_repetition_are_enforced(self):
        for limits, contract, calls in [
            (BudgetLimits(tool_calls=1), None, [("a", {}), ("b", {})]),
            (BudgetLimits(), {"allowed_tools": []}, [("a", {})]),
            (BudgetLimits(), None, [("a", {"query": "等 待期"}), ("a", {"query": "等待期"})]),
        ]:
            budget = ExecutionBudget(limits)
            with self.subTest(calls=calls), self.assertRaises(BudgetExceeded):
                for name, args in calls:
                    budget.start_tool(name, args, contract)

    def test_checkpoint_restore_keeps_usage_deadline_and_query_signatures(self):
        budget = ExecutionBudget(BudgetLimits())
        budget.start_tool("query", {"id": 2})
        restored = ExecutionBudget.restore(budget.snapshot())
        self.assertEqual(restored.deadline, budget.deadline)
        with self.assertRaises(BudgetExceeded):
            restored.start_tool("query", {"id": 2})

    async def test_parallel_requests_have_separate_budget_contexts(self):
        async def run():
            budget = ExecutionBudget(BudgetLimits(model_calls=1))
            with budget_scope(budget):
                await FakeListChatModel(responses=["ok"], callbacks=[BudgetCallback()]).ainvoke("问题")
            return budget.snapshot()
        a, b = await asyncio.gather(run(), run())
        self.assertEqual((a["model_calls"], b["model_calls"]), (1, 1))

    def test_factory_attaches_callback_and_disables_hidden_retries(self):
        from app.infra.llm import create_chat_model
        with patch("app.infra.llm.ChatOpenAI") as constructor:
            create_chat_model()
        args = constructor.call_args.kwargs
        self.assertIsInstance(args["callbacks"][0], BudgetCallback)
        self.assertEqual(args["max_retries"], 0)
        self.assertEqual(args["max_tokens"], settings.harness.model_output_tokens)


class Phase2WorkflowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = {"configurable": {"thread_id": str(uuid4())}}
        self.supervisor = SimpleNamespace(
            decide=AsyncMock(return_value=SupervisorDecision(next_agent="direct_response")),
            respond=AsyncMock(return_value=AIMessage("已记录")),
        )
        self.worker = SimpleNamespace(ainvoke=AsyncMock())
        self.verifier = SimpleNamespace(verify=AsyncMock(return_value=[]))

    async def graph(self, saver=None, summary=False):
        return await init_insurance_agent(saver or InMemorySaver(), supervisor=self.supervisor, advisor=self.worker,
                                          chitchat=self.worker, summary=summary, verifier=self.verifier)

    async def run_graph(self, graph, text):
        return await graph.ainvoke({"messages": [user(text)]}, self.config)

    async def test_profile_survives_summary_and_graph_rebuild(self):
        saver = InMemorySaver()
        graph = await self.graph(saver)
        await self.run_graph(graph, "我30岁，每年预算5000元，我没有高血压")

        async def compact(state, runtime):
            return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES),
                                  HumanMessage("旧摘要：预算9000", additional_kwargs={"context_summary": True}),
                                  state["messages"][-1]]}

        rebuilt = await self.graph(saver, SimpleNamespace(abefore_model=compact))
        state = await self.run_graph(rebuilt, "预算改成3000元，其他不变")
        self.assertEqual(state["user_profile"]["consultation"]["budget"]["value"], 3000)
        self.assertEqual(state["user_profile"]["subjects"]["self"]["age"]["value"], 30)
        self.assertEqual(state["task_contract"]["requirements"][0]["kind"], "facts_update")
        self.assertEqual(self.supervisor.respond.call_args.args[0]["user_profile"], state["user_profile"])

    async def test_summary_and_supervisor_share_model_call_limit(self):
        model = FakeListChatModel(responses=["内部"], callbacks=[BudgetCallback()])

        async def compact(state, runtime):
            await model.ainvoke("摘要")

        async def decide(state):
            await model.ainvoke("主管")
            return SupervisorDecision(next_agent="direct_response")

        self.supervisor.decide.side_effect = decide
        with patch.object(settings.harness, "max_model_calls", 1):
            state = await self.run_graph(await self.graph(summary=SimpleNamespace(abefore_model=compact)), "预算3000元")
        self.assertEqual(state["messages"][-1].text, BUDGET_REPLY)
        self.assertEqual(state["execution_budget"]["model_calls"], 1)
        self.assertEqual(state["user_profile"]["consultation"]["budget"]["value"], 3000)
        self.supervisor.respond.assert_not_awaited()

    async def test_summary_advisor_rerank_response_and_review_use_one_budget(self):
        model = FakeListChatModel(responses=["内部结果"], callbacks=[BudgetCallback()])

        async def compact(state, runtime):
            await model.ainvoke("摘要")

        async def decide(state):
            await model.ainvoke("调度")
            return SupervisorDecision(next_agent="recommendation_plan", task="查询等待期")

        async def worker(*args):
            await model.ainvoke("顾问")
            with tool_execution("retrieve_insurance_clause", {"product_id": 2}) as execution:
                await model.ainvoke("重排")
                chunk = SimpleNamespace(id="p", product_id=2, content="等待期180日", clause_name="条款", section_path=["2.1"])
                item = register_clauses(execution, [chunk])[0]
            return {"structured_response": WorkerResult(status="completed", result="等待期180日",
                                                         evidence_ids=[item["evidence_id"]])}

        async def respond(state):
            return await model.ainvoke("答案")

        async def verify(state, answer):
            await model.ainvoke("审查")
            return []

        self.supervisor.decide.side_effect = decide
        self.supervisor.respond.side_effect = respond
        self.worker.ainvoke.side_effect = worker
        self.verifier.verify.side_effect = verify
        with patch.object(settings.harness, "max_model_calls", 6):
            state = await self.run_graph(await self.graph(summary=SimpleNamespace(abefore_model=compact)), "等待期多久")
        self.assertEqual(state["execution_budget"]["model_calls"], 6)
        self.assertEqual(state["execution_budget"]["tool_calls"], 1)
        self.assertEqual(state["delivery_status"], "passed")
        with patch.object(settings.harness, "max_model_calls", 5):
            state = await self.run_graph(await self.graph(summary=SimpleNamespace(abefore_model=compact)), "等待期多久")
        self.assertEqual(state["messages"][-1].text, BUDGET_REPLY)
        self.assertEqual(state["execution_budget"]["model_calls"], 5)

    async def test_whole_turn_timeout_stops_before_reply_generation(self):
        async def slow(state):
            await asyncio.sleep(1)
            return SupervisorDecision(next_agent="direct_response")

        self.supervisor.decide.side_effect = slow
        started = time.perf_counter()
        with patch.object(settings.harness, "max_seconds", 0.1):
            state = await self.run_graph(await self.graph(), "预算改成3000元")
        self.assertLess(time.perf_counter() - started, 0.8)
        self.assertEqual(state["messages"][-1].text, BUDGET_REPLY)
        self.supervisor.respond.assert_not_awaited()

    async def test_tool_quota_exhaustion_does_not_enter_retry_or_verifier(self):
        self.supervisor.decide.return_value = SupervisorDecision(next_agent="recommendation_plan", task="查询等待期")

        async def worker(*args):
            with tool_execution("retrieve_insurance_clause", {"query": "等待期", "product_id": 2}):
                pass
            with tool_execution("retrieve_insurance_clause", {"query": "章节2.1", "product_id": 2}):
                self.fail("第二次工具调用不应真正执行")

        self.worker.ainvoke.side_effect = worker
        with patch.object(settings.harness, "max_tool_calls", 1):
            state = await self.run_graph(await self.graph(), "查询等待期")
        self.assertEqual(state["messages"][-1].text, BUDGET_REPLY)
        self.assertEqual(state["execution_budget"]["tool_calls"], 1)
        self.worker.ainvoke.assert_awaited_once()
        self.verifier.verify.assert_not_awaited()

    async def test_budget_resets_each_turn_but_profile_persists(self):
        model = FakeListChatModel(responses=["已记录"], callbacks=[BudgetCallback()])

        async def respond(state):
            return await model.ainvoke(state["messages"])

        self.supervisor.respond.side_effect = respond
        with patch.object(settings.harness, "max_model_calls", 1):
            graph = await self.graph()
            first = await self.run_graph(graph, "我30岁，每年预算5000元")
            second = await self.run_graph(graph, "预算改成3000元")
        self.assertEqual(first["execution_budget"]["model_calls"], 1)
        self.assertEqual(second["execution_budget"]["model_calls"], 1)
        self.assertEqual(second["user_profile"]["subjects"]["self"]["age"]["value"], 30)
        self.assertEqual(second["delivery_status"], "not_required")

    async def test_catalog_request_cannot_bypass_contract_via_direct_route(self):
        async def worker(*args):
            return {"structured_response": WorkerResult(status="needs_user_input", result="请确认险种", missing_fields=["险种"])}

        self.worker.ainvoke.side_effect = worker
        state = await self.run_graph(await self.graph(), "帮我查询产品并推荐")
        self.worker.ainvoke.assert_awaited_once()
        self.assertEqual(state["task_contract"]["route"], "recommendation_plan")
        self.assertEqual(state["task_contract"]["requirements"][0]["kind"], "catalog_lookup")


if __name__ == "__main__":
    unittest.main(verbosity=2)
