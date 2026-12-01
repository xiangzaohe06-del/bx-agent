import asyncio
import copy
import json
import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.orchestrator import init_insurance_agent
from app.agents.schemas import SupervisorDecision, WorkerResult
from app.agents.tools import query_candidate_products
from app.agents.tools import retrieve_insurance_clause
from app.harness.evidence import (
    evidence_scope, tool_execution, register_clauses, register_products, validate_worker,
)
from app.harness.validation import DeliveryVerifier, GroundingReview, SAFE_REPLY, check_review
from app.modules.chat.schema import ChatRequest
from app.modules.chat.service import ChatService


CLAUSE = SimpleNamespace(id="parent-1", product_id=2, clause_name="测试条款.pdf",
                         section_path=["2.1 等待期"], content="等待期为180日，自合同生效日起计算。")


def clause_evidence(chunk=CLAUSE, query="等待期"):
    with tool_execution("retrieve_insurance_clause", {"query": query, "k": 2, "product_id": 2}) as call:
        return register_clauses(call, [chunk])[0]


def supported_review(evidence, answer="等待期为180日"):
    return {
        "all_claims_checked": True, "answers_question": True, "no_business_claims": False,
        "claims": [{"claim": answer, "kind": "clause", "product_id": 2,
                    "evidence_id": evidence["evidence_id"], "quote": "等待期为180日"}], "issues": [],
    }


class EvidenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_tool_registers_catalog_evidence_and_keeps_ids_in_model_content(self):
        with evidence_scope("turn", "task") as ledger, \
                patch("app.agents.tools.AsyncSessionFactory") as factory, \
                patch("app.agents.tools.ProductService") as service:
            service.return_value.list_candidates = AsyncMock(return_value=[{"id": 2, "name": "测试产品"}])
            message = await query_candidate_products.ainvoke({
                "type": "tool_call", "id": "call-1", "name": "query_candidate_products",
                "args": {"categories": ["critical_illness"]},
            })
        self.assertEqual(ledger.observations[0]["status"], "ok")
        self.assertEqual(ledger.evidence[0]["product_id"], 2)
        self.assertEqual(message.artifact["evidence"], ledger.evidence)
        self.assertIn(ledger.evidence[0]["evidence_id"], message.content)
        result = WorkerResult(status="completed", result="找到产品", evidence_ids=[ledger.evidence[0]["evidence_id"]])
        self.assertEqual(validate_worker(result, ledger, requires_clause=False), [])

    async def test_empty_and_failed_tool_are_distinct_and_errors_are_redacted(self):
        for products, expected in [([], "empty"), (TimeoutError("private-response"), "error")]:
            with evidence_scope("turn", "task") as ledger, \
                    patch("app.agents.tools.AsyncSessionFactory"), \
                    patch("app.agents.tools.ProductService") as service:
                service.return_value.list_candidates = AsyncMock(
                    **({"side_effect": products} if isinstance(products, Exception) else {"return_value": products})
                )
                if isinstance(products, Exception):
                    with self.assertRaises(TimeoutError):
                        await query_candidate_products.ainvoke({"categories": ["life"]})
                else:
                    self.assertEqual(await query_candidate_products.ainvoke({"categories": ["life"]}), [])
            self.assertEqual(ledger.observations[0]["status"], expected)
            self.assertEqual(ledger.evidence, [])
            self.assertNotIn("private-response", str(ledger))

    async def test_parallel_requests_have_independent_ledgers(self):
        async def run(turn):
            with evidence_scope(turn, "task") as ledger:
                await asyncio.sleep(0)
                item = clause_evidence()
                await asyncio.sleep(0)
            return ledger, item

        results = await asyncio.gather(run("a"), run("b"))
        for (ledger, item), turn in zip(results, ["a", "b"]):
            self.assertEqual([e["turn_id"] for e in ledger.evidence], [turn])
            self.assertEqual(item["turn_id"], turn)
        self.assertNotEqual(results[0][1]["evidence_id"], results[1][1]["evidence_id"])

    def test_sources_and_fabricated_ids_do_not_prove_completion(self):
        with evidence_scope("turn", "task") as ledger:
            result = WorkerResult(status="completed", result="等待期90日", sources=["真实条款"],
                                  evidence_ids=["invented"])
        errors = validate_worker(result, ledger, requires_clause=True)
        self.assertGreaterEqual(len(errors), 3)

    def test_catalog_cannot_prove_clause_and_other_products_are_rejected(self):
        with evidence_scope("turn", "task") as ledger:
            with tool_execution("query_candidate_products", {}) as call:
                item = register_products(call, [{"id": 2, "name": "产品"}])[0]
        result = WorkerResult(status="completed", result="等待期", evidence_ids=[item["evidence_id"]])
        self.assertIn("条款", str(validate_worker(result, ledger, requires_clause=True)))
        wrong = SimpleNamespace(**{**vars(CLAUSE), "product_id": 3})
        with evidence_scope("turn", "task") as ledger:
            with self.assertRaises(ValueError):
                clause_evidence(wrong)
        self.assertEqual(ledger.evidence, [])
        self.assertEqual(ledger.observations[0]["status"], "error")

    def test_previous_task_evidence_cannot_be_used_for_completion(self):
        with evidence_scope("turn", "task1"):
            item = clause_evidence()
        with evidence_scope("turn", "task2") as ledger:
            clause_evidence()
        result = WorkerResult(status="completed", result="等待期180日", evidence_ids=[item["evidence_id"]])
        self.assertIn("非本任务", str(validate_worker(result, ledger, requires_clause=True)))

    def test_partially_registered_but_failed_call_cannot_prove_completion(self):
        wrong = SimpleNamespace(**{**vars(CLAUSE), "product_id": 3})
        with evidence_scope("turn", "task") as ledger:
            with self.assertRaises(ValueError):
                with tool_execution("retrieve_insurance_clause", {"product_id": 2}) as call:
                    register_clauses(call, [CLAUSE, wrong])
        result = WorkerResult(status="completed", result="等待期180日",
                              evidence_ids=[ledger.evidence[0]["evidence_id"]])
        self.assertTrue(validate_worker(result, ledger, requires_clause=True))


class DeliveryVerifierTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        with evidence_scope("turn", "task"):
            self.evidence = clause_evidence()
        self.answer = "等待期为180日"
        self.review = supported_review(self.evidence)
        self.state = {"turn_id": "turn", "messages": [HumanMessage("等待期多久？")],
                      "evidence": [self.evidence]}

    def check(self, raw=None, evidence=None, turn="turn"):
        return check_review(self.answer, GroundingReview.model_validate(raw or self.review),
                            [self.evidence] if evidence is None else evidence, turn)

    def test_supported_answer_passes(self):
        self.assertEqual(self.check(), [])

    def test_unknown_id_wrong_product_catalog_substitution_and_fake_quotes_fail(self):
        for field, value in [("evidence_id", "fake"), ("product_id", 3), ("kind", "catalog"),
                             ("quote", "等待期90日"), ("claim", "答案中没有的文字")]:
            with self.subTest(field=field):
                raw = copy.deepcopy(self.review)
                raw["claims"][0][field] = value
                self.assertTrue(self.check(raw))

    def test_stale_and_modified_evidence_fail(self):
        self.assertTrue(self.check(turn="next-turn"))
        changed = {**self.evidence, "text": "等待期为90日"}
        self.assertIn("指纹", str(self.check(evidence=[changed])))

    def test_incomplete_review_unsupported_claim_or_wrong_question_fails(self):
        for update in [{"all_claims_checked": False}, {"answers_question": False},
                       {"no_business_claims": True}, {"issues": ["答案漏掉起算条件"]}]:
            self.assertTrue(self.check({**self.review, **update}))

    async def test_online_verifier_uses_actual_evidence_and_times_out(self):
        model = SimpleNamespace(ainvoke=AsyncMock(return_value=self.review))
        verifier = DeliveryVerifier(model, timeout_seconds=0.01)
        self.assertEqual(await verifier.verify(self.state, self.answer), [])
        payload = model.ainvoke.call_args.args[0][-1].text
        self.assertIn(self.evidence["evidence_id"], payload)
        self.assertNotIn("reference_outputs", payload)

        async def slow(*args, **kwargs):
            await asyncio.sleep(1)

        model.ainvoke.side_effect = slow
        with self.assertRaises(TimeoutError):
            await verifier.verify(self.state, self.answer)


class HarnessWorkflowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = {"configurable": {"thread_id": str(uuid4())}}
        self.supervisor = SimpleNamespace(
            decide=AsyncMock(return_value=SupervisorDecision(
                next_agent="recommendation_plan", task="查询等待期", requires_clause_evidence=True)),
            respond=AsyncMock(return_value=AIMessage("等待期为180日")),
        )
        self.worker = SimpleNamespace(ainvoke=AsyncMock(side_effect=self.grounded_worker))
        self.verifier = SimpleNamespace(verify=AsyncMock(return_value=[]))

    async def grounded_worker(self, *args):
        item = clause_evidence(query=args[0]["current_task"] if args else "等待期")
        return {"structured_response": WorkerResult(status="completed", result="等待期为180日",
                                                     evidence_ids=[item["evidence_id"]])}

    async def graph(self, verifier=None):
        return await init_insurance_agent(InMemorySaver(), supervisor=self.supervisor, advisor=self.worker,
                                          chitchat=self.worker, summary=False, verifier=verifier or self.verifier)

    async def run_graph(self, graph=None, question="测试产品等待期多久？"):
        return await (graph or await self.graph()).ainvoke({"messages": [HumanMessage(question)]}, self.config)

    async def test_completed_without_actual_evidence_is_blocked_after_one_repair(self):
        self.worker.ainvoke.side_effect = None
        self.worker.ainvoke.return_value = {
            "structured_response": WorkerResult(status="completed", result="等待期90日", sources=["2.1"]),
            "evidence": [{"evidence_id": "model-forged"}],
        }
        state = await self.run_graph()
        self.assertEqual(state["delivery_status"], "blocked")
        self.assertEqual(state["verification_repair_count"], 1)
        self.assertEqual(self.worker.ainvoke.await_count, 2)
        self.assertEqual(state["messages"][-1].text, SAFE_REPLY)
        self.assertEqual(state["evidence"], [])
        self.supervisor.respond.assert_not_awaited()

    async def test_one_meaningful_repair_can_recover(self):
        attempts = 0

        async def worker(*args):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return {"structured_response": WorkerResult(status="completed", result="无依据结论")}
            self.assertIn("核查缺口", args[0]["current_task"])
            return await self.grounded_worker()

        self.worker.ainvoke.side_effect = worker
        state = await self.run_graph()
        self.assertEqual(state["delivery_status"], "passed")
        self.assertEqual(state["verification_repair_count"], 1)
        self.assertEqual(state["messages"][-1].text, "等待期为180日")

    async def test_delivery_failure_repairs_once_and_never_publishes_bad_draft(self):
        self.supervisor.respond.side_effect = [AIMessage("错误草稿"), AIMessage("等待期为180日")]
        self.verifier.verify.side_effect = [["草稿事实缺乏支持"], []]
        state = await self.run_graph()
        self.assertEqual(state["delivery_status"], "passed")
        self.assertEqual(self.worker.ainvoke.await_count, 2)
        self.assertEqual([m.text for m in state["messages"]], ["测试产品等待期多久？", "等待期为180日"])
        self.assertEqual(state["response_draft"], "")

    async def test_failed_repair_does_not_enter_normal_retry_loop(self):
        attempts = 0

        async def worker(*args):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return {"structured_response": WorkerResult(status="completed", result="无依据结论")}
            raise TimeoutError("private-tool-response")

        self.worker.ainvoke.side_effect = worker
        state = await self.run_graph()
        self.assertEqual(state["delivery_status"], "blocked")
        self.assertEqual(self.worker.ainvoke.await_count, 2)
        self.supervisor.decide.assert_awaited_once()
        self.assertEqual(state["messages"][-1].text, SAFE_REPLY)

    async def test_verifier_failure_is_closed_without_retrying_tools_or_leaking_errors(self):
        self.verifier.verify.side_effect = TimeoutError("private-review-response")
        state = await self.run_graph()
        self.assertEqual(state["delivery_status"], "blocked")
        self.worker.ainvoke.assert_awaited_once()
        self.assertEqual(state["messages"][-1].text, SAFE_REPLY)
        self.assertNotIn("private-review-response", str(state))

    async def test_repair_respects_total_delegation_limit(self):
        self.verifier.verify.return_value = ["无法核实答案"]
        with patch("app.agents.orchestrator.settings.supervisor.max_delegations", 1):
            state = await self.run_graph()
        self.assertEqual(state["delivery_status"], "blocked")
        self.worker.ainvoke.assert_awaited_once()
        self.assertEqual(state["verification_repair_count"], 0)

    async def test_clause_request_cannot_take_direct_response_shortcut(self):
        self.supervisor.decide.return_value = SupervisorDecision(next_agent="direct_response")
        state = await self.run_graph()
        self.assertEqual(state["delivery_status"], "passed")
        self.worker.ainvoke.assert_awaited_once()

    async def test_new_turn_clears_evidence_and_cannot_reuse_previous_ids(self):
        graph = await self.graph()
        first = await self.run_graph(graph)
        old_id = first["evidence"][0]["evidence_id"]

        async def stale(*args):
            clause_evidence()
            return {"structured_response": WorkerResult(status="completed", result="旧条款结论",
                                                         evidence_ids=[old_id])}

        self.worker.ainvoke.side_effect = stale
        state = await self.run_graph(graph)
        self.assertNotEqual(first["turn_id"], state["turn_id"])
        self.assertNotIn(old_id, [e["evidence_id"] for e in state["evidence"]])
        self.assertEqual(state["delivery_status"], "blocked")

    async def test_simple_update_does_not_call_verifier_or_tools(self):
        self.supervisor.decide.return_value = SupervisorDecision(next_agent="direct_response")
        state = await self.run_graph(question="预算改成3000，其他不变")
        self.assertEqual(state["delivery_status"], "not_required")
        self.worker.ainvoke.assert_not_awaited()
        self.verifier.verify.assert_not_awaited()

    async def test_actual_tool_to_ledger_to_online_verifier_to_delivery(self):
        # 只替换检索外部依赖和模型响应，实际运行工具包装、账本、核查器与主图。
        fake_rag = SimpleNamespace(retriever=SimpleNamespace(
            retrieve_with_trace=AsyncMock(return_value=([CLAUSE], {"parents": ["trace-only"]}))))

        async def worker(*args):
            message = await retrieve_insurance_clause.ainvoke({
                "type": "tool_call", "id": "actual-call", "name": "retrieve_insurance_clause",
                "args": {"query": "等待期", "k": 2, "product_id": 2},
            })
            item = message.artifact["evidence"][0]
            return {"structured_response": WorkerResult(status="completed", result="等待期为180日",
                                                         evidence_ids=[item["evidence_id"]])}

        async def review(messages, **kwargs):
            payload = json.loads(messages[-1].text)
            self.assertEqual(payload["evidence"][0]["product_id"], 2)
            self.assertNotIn("trace-only", messages[-1].text)
            result = supported_review(payload["evidence"][0])
            result["requirements"] = [{"requirement_id": item["id"], "verdict": "satisfied",
                                       "evidence_ids": [payload["evidence"][0]["evidence_id"]],
                                       "reason": "已回答本轮问题"}
                                      for item in payload["task_contract"]["requirements"]]
            return result

        self.worker.ainvoke.side_effect = worker
        verifier = DeliveryVerifier(SimpleNamespace(ainvoke=AsyncMock(side_effect=review)))
        with patch.dict(sys.modules, {"app.rag": fake_rag}):
            state = await self.run_graph(await self.graph(verifier=verifier))
        self.assertEqual(state["delivery_status"], "passed")
        self.assertEqual(state["evidence"][0]["parent_id"], "parent-1")
        self.assertEqual(state["messages"][-1].text, "等待期为180日")

    async def test_rejected_model_stream_never_reaches_sse_or_history(self):
        model = FakeListChatModel(responses=["错误草稿：保证赔付"])

        async def respond(state):
            return await model.ainvoke(state["messages"])

        self.supervisor.respond.side_effect = respond
        self.verifier.verify.return_value = ["无依据的赔付承诺"]
        graph = await self.graph()
        thread = uuid4()
        service = ChatService(None, graph)
        service.repository.required_owner = AsyncMock(return_value=True)
        with patch("app.modules.chat.service.archive_messages", new_callable=AsyncMock) as archive:
            events = [event async for event in service.chat_stream(
                1, ChatRequest(thread_id=thread, message="测试产品等待期多久？"))]
        self.assertEqual("".join(e.data for e in events if e.event == "message"), SAFE_REPLY)
        self.assertNotIn("错误草稿", str(archive.call_args.args[1]))
        self.assertEqual(events[-1].event, "done")


if __name__ == "__main__":
    unittest.main(verbosity=2)
