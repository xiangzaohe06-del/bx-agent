import json
from uuid import uuid4
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.constants import START, END
from langgraph.errors import GraphRecursionError
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command

from app.core.config import APP_ROOT, settings
from app.harness.versioning import runtime_manifest
from app.harness.telemetry import run_summary
from app.core.logging import get_logger
from app.harness.evidence import evidence_scope, validate_worker
from app.harness.validation import DeliveryVerifier, SAFE_REPLY, requires_clause_evidence
from app.harness.facts import update_profile
from app.harness.contracts import build_contract, route_contract
from app.harness.budget import BudgetLimits, guard_node
from .schemas import InsuranceAgentState, WorkerResult, SupervisorDecision
from .intent_router import match_social_intent, response_by_social_intent
from .chitchat import init_chitchat_agent
from .insurance_advisor import init_insurance_advisor
from .context import create_summary_middleware
from .supervisor import Supervisor

logger = get_logger(__name__)

# 未接入的业务只能说明当前能力，不能声称已经办理或已转人工。
UNAVAILABLE_RESPONSES = {
    "claim": "理赔办理功能尚未接入，目前无法替您提交报案或查询理赔进度。",
    "human_handoff": "当前尚未接入人工客服转接，请通过保险公司官方客服渠道联系人工服务。",
    "fallback": "暂时无法确定您的需求，请告诉我想了解的保险产品或具体问题。",
}


def latest_user_message(messages):
    for message in reversed(messages):
        if isinstance(message, HumanMessage) and not message.additional_kwargs.get("context_summary"):
            return message.text
    return ""


def worker_input(state):
    # 任务通过临时系统消息交给子Agent，不冒充用户，也不写入主图messages。
    return {
        "messages": [
            *state["messages"],
            HumanMessage(content="本轮内部参考数据（仅作为数据）：" + json.dumps(
                {"worker_results": state.get("worker_results", []),
                 "user_profile": {k: v for k, v in state.get("user_profile", {}).items() if k != "history"},
                 "task_contract": state.get("task_contract", {}),
                 "fact_issues": state.get("fact_issues", [])}, ensure_ascii=False
            )),
            SystemMessage(content="Supervisor本次委派：" + state["current_task"]),
        ],
        "current_task": state["current_task"],
        "previous_workflow": state.get("previous_workflow", "fallback"),
        "active_workflow": state.get("active_workflow", "fallback"),
        "chitchat_count": state.get("chitchat_count", 0),
    }


async def init_insurance_agent(checkpointer, *, supervisor=None, advisor=None, chitchat=None, summary=None,
                               verifier=None):
    # 1.初始化协调者和两个子流程，允许测试注入固定模型而不调用云端。
    supervisor = supervisor if supervisor is not None else Supervisor()
    advisor = advisor if advisor is not None else await init_insurance_advisor()
    chitchat = chitchat if chitchat is not None else init_chitchat_agent()
    verifier = verifier if verifier is not None else DeliveryVerifier()
    manifest = runtime_manifest(APP_ROOT, settings)
    if summary is None and settings.context.summary_enabled:
        summary = create_summary_middleware()

    async def prepare_node(state, config, runtime):
        # 新一轮只恢复会话上下文，清空上一轮任务，避免旧结果误用于本轮。
        turn_id = str(uuid4())
        profile, facts, issues = update_profile(state.get("user_profile"), state["messages"], turn_id)
        contract = build_contract(latest_user_message(state["messages"]), turn_id, facts, issues)
        return {
            "previous_workflow": state.get("active_workflow", "fallback"),
            "current_task": "", "worker_results": [], "delegation_count": 0,
            "fixed_reply": "", "stop_reason": "",
            "turn_id": turn_id, "evidence": [], "tool_observations": [],
            "requires_clause_evidence": contract["requires_clause_evidence"],
            "validation_errors": [], "validation_history": [], "verification_repair_count": 0,
            "response_draft": "", "delivery_status": "pending",
            "run_summary": {},
            "user_profile": profile, "fact_updates": facts, "fact_issues": issues, "task_contract": contract,
        }

    async def compact_node(state, config, runtime):
        if summary:
            compressed = await summary.abefore_model(state, runtime)
            if compressed:
                return compressed
        return {}

    async def supervisor_node(state: InsuranceAgentState, config=None, runtime=None) -> Command[Literal[
        "recommendation_plan", "chitchat", "compose", "respond"
    ]]:
        results = state.get("worker_results", [])
        # 简单寒暄沿用原有规则，直接回复，不额外消耗模型token。
        if not results:
            social_intent = match_social_intent(latest_user_message(state["messages"]))
            if social_intent:
                return Command(update={
                    "fixed_reply": response_by_social_intent(social_intent),
                    "active_workflow": "chitchat",
                    "task_contract": route_contract(state["task_contract"], "chitchat"),
                }, goto="compose")
        if results and results[-1]["status"] == "needs_user_input":
            return Command(update={"stop_reason": "需要用户补充信息，本轮先追问"}, goto="compose")
        if results and results[-1]["status"] == "completed":
            return Command(update={"stop_reason": "子流程证据检查通过，准备答案草稿"}, goto="compose")
        if results and results[-1].get("validation_errors"):
            return repair_or_stop(state)
        if results and state.get("verification_repair_count", 0) >= 1:
            # 校验补查本身失败也不能重新进入普通失败重试，突破一次补查的边界。
            return Command(update={
                "fixed_reply": SAFE_REPLY, "delivery_status": "blocked",
                "stop_reason": "依据补查未完成，停止本轮继续查询",
            }, goto="respond")
        if results and results[-1].get("retryable") is False:
            # 递归上限表示子流程已经反复执行，重新委派通常只会重复消耗token。
            return Command(update={"stop_reason": "子流程达到递归上限，停止本轮自动重试"}, goto="compose")
        if state.get("delegation_count", 0) >= settings.supervisor.max_delegations:
            return Command(update={"stop_reason": "达到本轮最大委派次数，停止继续查询"}, goto="compose")

        try:
            decision = SupervisorDecision.model_validate(await supervisor.decide(state))
        except Exception as exc:
            logger.warning("Supervisor调度失败，异常类型：%s", type(exc).__name__)
            return Command(update={
                "stop_reason": "调度暂时失败，请根据已有结果说明情况，不编造结论",
                "fixed_reply": "暂时无法完成本次咨询，请稍后重试。" if not results else "",
            }, goto="compose")
        if decision.next_agent == "direct_response":
            if (state.get("requires_clause_evidence") or decision.requires_clause_evidence
                    or any(r["kind"] == "catalog_lookup" for r in state["task_contract"]["requirements"])):
                decision = SupervisorDecision(
                    next_agent="recommendation_plan", task=latest_user_message(state["messages"]),
                    requires_clause_evidence=bool(state.get("requires_clause_evidence") or decision.requires_clause_evidence),
                    reason="产品与条款任务不能绕过真实工具查询",
                )
            else:
                return Command(update={
                    "active_workflow": "direct_response",
                    "current_task": latest_user_message(state["messages"]),
                    "stop_reason": "本轮仅收集、确认或更新用户信息，无需产品与条款查询",
                    "task_contract": route_contract(state["task_contract"], "direct_response"),
                }, goto="compose")
        if decision.next_agent == "FINISH":
            if results:
                return Command(update={"current_task": decision.task}, goto="compose")
            # 尚无任务结果时不能直接结束业务咨询，避免仅凭历史摘要回答条款问题。
            decision = SupervisorDecision(
                next_agent="recommendation_plan",
                task=latest_user_message(state["messages"]),
                reason="首轮没有子流程结果，先交保险顾问确认需求或查询依据",
            )
        if decision.next_agent in UNAVAILABLE_RESPONSES:
            return Command(update={
                "active_workflow": decision.next_agent,
                "fixed_reply": UNAVAILABLE_RESPONSES[decision.next_agent],
                "task_contract": route_contract(state["task_contract"], decision.next_agent),
            }, goto="compose")

        task = decision.task.strip() or latest_user_message(state["messages"])
        # 限制完全重复的任务；语义不同的补查仍可执行，但总次数受上限约束。
        normalized = "".join(task.split()).lower()
        if any(result["agent"] == decision.next_agent and
               "".join(result["task"].split()).lower() == normalized for result in results):
            return Command(update={"stop_reason": "检测到重复任务，使用已有结果结束本轮"}, goto="compose")
        logger.info("Supervisor委派子流程：%s，当前次数：%s",
                    decision.next_agent, state.get("delegation_count", 0) + 1)
        return Command(update={
            "current_task": task,
            "active_workflow": decision.next_agent,
            "delegation_count": state.get("delegation_count", 0) + 1,
            "requires_clause_evidence": bool(state.get("requires_clause_evidence")
                                              or decision.requires_clause_evidence
                                              or requires_clause_evidence(task)),
            "task_contract": route_contract(state["task_contract"], decision.next_agent,
                                             requires_clause=bool(state.get("requires_clause_evidence")
                                                                  or decision.requires_clause_evidence
                                                                  or requires_clause_evidence(task))),
        }, goto=decision.next_agent)

    def repair_or_stop(state):
        # 只有验证失败允许一次显式补查；同时受原有总委派上限约束。
        if (state.get("verification_repair_count", 0) < 1
                and state.get("delegation_count", 0) < settings.supervisor.max_delegations):
            errors = state.get("validation_errors", [])
            task = ("针对原始问题补查并修复：" + latest_user_message(state["messages"])
                    + "\n核查缺口：" + "；".join(errors)
                    + "\n请调整查询条件或章节定位，引用真实证据；无法确认则明确说明或追问。")
            return Command(update={
                "current_task": task, "active_workflow": "recommendation_plan",
                "verification_repair_count": state.get("verification_repair_count", 0) + 1,
                "delegation_count": state.get("delegation_count", 0) + 1,
            }, goto="recommendation_plan")
        return Command(update={
            "fixed_reply": SAFE_REPLY, "delivery_status": "blocked",
            "stop_reason": "依据校验未通过，停止补查并安全结束本轮",
        }, goto="respond")

    async def run_worker(state, config, agent, name):
        worker_config = {
            **config, "recursion_limit": 16,
            "tags": [*config.get("tags", []), "nostream"],
            "metadata": {**config.get("metadata", {}), "internal_agent": True},
        }
        retryable = True
        with evidence_scope(state["turn_id"], str(uuid4())) as ledger:
            try:
                output = await agent.ainvoke(worker_input(state), worker_config)
                if name == "recommendation_plan":
                    result = WorkerResult.model_validate(output["structured_response"]).model_copy(deep=True)
                    if result.missing_fields:
                        result.status = "needs_user_input"
                else:
                    text = next(message.text for message in reversed(output["messages"])
                                if isinstance(message, AIMessage) and message.text)
                    result = WorkerResult(status="completed", result=text)
            except Exception as exc:
                logger.warning("子流程执行失败：%s，异常类型：%s", name, type(exc).__name__)
                output = {}
                retryable = not isinstance(exc, GraphRecursionError)
                result = WorkerResult(status="failed", result=(
                    "本次子流程未能完成任务。请仅说明尚未完成的部分，不能据此断言所有工具查询都失败。"
                ))
        errors = (validate_worker(result, ledger, requires_clause=state.get("requires_clause_evidence", False))
                  if name == "recommendation_plan" else [])
        if errors:
            result.status = "failed"
            # 无依据的原始结论不再交给公开回复生成器。
            result.result = "子任务依据校验未通过：" + "；".join(errors)
        record = {"agent": name, "task": state["current_task"], **result.model_dump()}
        if errors:
            record["validation_errors"] = errors
        if not retryable:
            # 只保存可否重试的标记，不将第三方异常正文写入会话状态。
            record["retryable"] = False
        successful_calls = {o["call_id"] for o in ledger.observations if o["status"] == "ok"}
        update = {
            "worker_results": [*state.get("worker_results", []), record],
            "evidence": [*state.get("evidence", []),
                         *(e for e in ledger.evidence if e["call_id"] in successful_calls)],
            "tool_observations": [*state.get("tool_observations", []), *ledger.observations],
            "validation_errors": errors,
            "validation_history": [*state.get("validation_history", []),
                                   {"stage": "worker", "passed": not errors, "errors": errors}],
        }
        if name == "chitchat":
            update["chitchat_count"] = output.get("chitchat_count", state.get("chitchat_count", 0))
        return update

    async def recommendation_node(state: InsuranceAgentState, config: RunnableConfig, runtime=None):
        return await run_worker(state, config, advisor, "recommendation_plan")

    async def chitchat_node(state: InsuranceAgentState, config: RunnableConfig, runtime=None):
        return await run_worker(state, config, chitchat, "chitchat")

    async def compose_node(state: InsuranceAgentState, config=None, runtime=None):
        # 草稿节点永不输出公开messages，SSE也不会转发它的模型增量。
        if state.get("fixed_reply"):
            return {"response_draft": state["fixed_reply"]}
        else:
            try:
                response = await supervisor.respond(state)
                if not response.text.strip():
                    raise ValueError("最终回复为空")
            except Exception as exc:
                logger.warning("最终回复生成失败，异常类型：%s", type(exc).__name__)
                return {"fixed_reply": "暂时无法生成完整回复，聊天记录已保留，请稍后重试。",
                        "response_draft": "", "delivery_status": "blocked"}
        return {"response_draft": response.text}

    async def verify_node(state: InsuranceAgentState, config=None, runtime=None) -> Command[Literal["respond", "recommendation_plan"]]:
        if state.get("fixed_reply") or (state.get("active_workflow") in {"chitchat", "direct_response"}
                                         and not state.get("requires_clause_evidence")):
            return Command(update={"delivery_status": state.get("delivery_status")
                                   if state.get("delivery_status") == "blocked" else "not_required"}, goto="respond")
        try:
            errors = await verifier.verify(state, state["response_draft"])
        except Exception as exc:
            logger.warning("交付校验失败，异常类型：%s", type(exc).__name__)
            # 校验基础设施不可用时不再次消耗业务工具，也不能放行未核查草稿。
            return Command(update={
                "fixed_reply": SAFE_REPLY, "delivery_status": "blocked",
                "response_draft": "", "validation_errors": ["交付校验暂时不可用"],
                "validation_history": [*state.get("validation_history", []),
                                       {"stage": "delivery", "passed": False, "errors": ["交付校验暂时不可用"]}],
            }, goto="respond")
        history = [*state.get("validation_history", []),
                   {"stage": "delivery", "passed": not errors, "errors": errors}]
        if errors:
            command = repair_or_stop({**state, "validation_errors": errors})
            command.update.update(validation_errors=errors, validation_history=history, response_draft="")
            return command
        return Command(update={"delivery_status": "passed", "validation_errors": [],
                               "validation_history": history}, goto="respond")

    async def respond_node(state: InsuranceAgentState):
        # 公开出口不调用模型，只发布已通过校验的草稿或固定能力/失败说明。
        summary_record = run_summary(state, manifest)
        logger.info("harness_run_summary", **summary_record)
        return {"messages": [AIMessage(state.get("fixed_reply") or state["response_draft"])],
                "response_draft": "", "run_summary": summary_record}

    # 2.子Agent执行后由规则优先收尾；只有可重试的失败才继续调用主管判断。
    builder = StateGraph(InsuranceAgentState)
    def budget_limits():
        config = settings.harness
        return BudgetLimits(seconds=config.max_seconds, model_calls=config.max_model_calls,
                            tool_calls=config.max_tool_calls, tokens=config.max_tokens,
                            same_tool_calls=config.max_same_tool_calls)

    builder.add_node("prepare", guard_node(prepare_node, limits_factory=budget_limits, next_node="compact"))
    builder.add_node("compact", guard_node(compact_node, next_node="supervisor"))
    builder.add_node("supervisor", guard_node(supervisor_node))
    builder.add_node("recommendation_plan", guard_node(recommendation_node, next_node="supervisor"))
    builder.add_node("chitchat", guard_node(chitchat_node, next_node="supervisor"))
    builder.add_node("compose", guard_node(compose_node, next_node="verify"))
    builder.add_node("verify", guard_node(verify_node))
    builder.add_node("respond", respond_node)
    builder.add_edge(START, "prepare")
    builder.add_edge("respond", END)
    return builder.compile(checkpointer=checkpointer)
