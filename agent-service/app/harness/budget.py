"""每轮共享的时间、模型、工具与Token预算；节点结束时序列化进检查点。"""

import asyncio
import hashlib
import json
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from threading import RLock

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from langgraph.types import Command


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class BudgetLimits:
    seconds: float = 180
    model_calls: int = 16
    tool_calls: int = 8
    tokens: int = 240000
    same_tool_calls: int = 1


class ExecutionBudget:
    def __init__(self, limits: BudgetLimits, snapshot=None):
        snapshot = snapshot or {}
        self.limits = limits
        self.started_at = snapshot.get("started_at", time.time())
        self.deadline = snapshot.get("deadline", self.started_at + limits.seconds)
        self.model_calls = snapshot.get("model_calls", 0)
        self.tool_calls = snapshot.get("tool_calls", 0)
        self.charged_tokens = snapshot.get("charged_tokens", 0)
        self.known_usage_calls = snapshot.get("known_usage_calls", 0)
        self.unknown_usage_calls = snapshot.get("unknown_usage_calls", 0)
        self.signatures = dict(snapshot.get("tool_signatures", {}))
        self.reason = snapshot.get("exhausted_reason", "")
        self.pending = {}
        self.lock = RLock()

    @classmethod
    def restore(cls, snapshot):
        return cls(BudgetLimits(**snapshot["limits"]), snapshot)

    def deny(self, reason):
        self.reason = reason
        raise BudgetExceeded(reason)

    def check(self):
        if self.reason:
            raise BudgetExceeded(self.reason)
        if time.time() >= self.deadline:
            self.deny("本轮执行时间已用尽")

    def start_model(self, run_id, messages, params):
        with self.lock:
            self.check()
            if self.model_calls >= self.limits.model_calls:
                self.deny("本轮模型调用次数已用尽")
            # 字节数作保守估算，包含工具schema；它不是供应商计费Token的精确值。
            payload = [[m.model_dump(mode="json") for m in batch] for batch in messages]
            input_estimate = len(json.dumps(
                {"messages": payload, "tools": params.get("tools", []),
                 "response_format": params.get("response_format")},
                ensure_ascii=False, default=str,
            ).encode("utf-8")) + 128
            output_limit = params.get("max_completion_tokens") or params.get("max_tokens") or 2400
            reservation = input_estimate + output_limit
            if self.charged_tokens + sum(self.pending.values()) + reservation > self.limits.tokens:
                self.deny("本轮Token预留预算不足")
            self.model_calls += 1
            self.pending[str(run_id)] = reservation

    def finish_model(self, run_id, usage=None):
        with self.lock:
            reservation = self.pending.pop(str(run_id), None)
            if reservation is None:
                return
            if (usage and isinstance(usage.get("input_tokens"), int)
                    and isinstance(usage.get("output_tokens"), int)
                    and usage["input_tokens"] >= 0 and usage["output_tokens"] >= 0):
                self.charged_tokens += usage["input_tokens"] + usage["output_tokens"]
                self.known_usage_calls += 1
            else:
                # 用量缺失/取消/调用异常均保留整笔预留，不能误当作零消耗。
                self.charged_tokens += reservation
                self.unknown_usage_calls += 1
            if self.charged_tokens > self.limits.tokens:
                self.reason = "实际上报Token已超过本轮预算"

    def start_tool(self, name, arguments, contract=None):
        with self.lock:
            self.check()
            if contract is not None and name not in contract.get("allowed_tools", []):
                self.deny("工具不在本轮任务契约允许范围内")
            targets = contract.get("target_product_ids", []) if contract else []
            if name == "retrieve_insurance_clause" and targets and arguments.get("product_id") not in targets:
                self.deny("条款查询产品不在本轮任务契约的目标范围内")
            if self.tool_calls >= self.limits.tool_calls:
                self.deny("本轮工具调用次数已用尽")

            def normalize(value):
                if isinstance(value, str):
                    return re.sub(r"\s+", "", value).lower()
                if isinstance(value, list):
                    return [normalize(v) for v in value]
                if isinstance(value, dict):
                    return {k: normalize(v) for k, v in value.items()}
                return value

            signature = hashlib.sha256(json.dumps(
                [name, normalize(arguments)], ensure_ascii=False, sort_keys=True, default=str,
            ).encode()).hexdigest()
            if self.signatures.get(signature, 0) >= self.limits.same_tool_calls:
                self.deny("检测到本轮重复工具查询，请使用已有结果或调整查询条件")
            self.signatures[signature] = self.signatures.get(signature, 0) + 1
            self.tool_calls += 1

    def snapshot(self):
        with self.lock:
            return {
                "limits": asdict(self.limits), "started_at": self.started_at, "deadline": self.deadline,
                "model_calls": self.model_calls, "tool_calls": self.tool_calls,
                "charged_tokens": self.charged_tokens + sum(self.pending.values()),
                "known_usage_calls": self.known_usage_calls,
                "unknown_usage_calls": self.unknown_usage_calls + len(self.pending),
                "tool_signatures": dict(self.signatures), "exhausted_reason": self.reason,
            }


_current: ContextVar[ExecutionBudget | None] = ContextVar("insurance_execution_budget", default=None)
_contract: ContextVar[dict | None] = ContextVar("insurance_task_contract", default=None)


@contextmanager
def budget_scope(budget, contract=None):
    token = _current.set(budget)
    contract_token = _contract.set(contract)
    try:
        yield budget
    finally:
        _contract.reset(contract_token)
        _current.reset(token)


def check_tool_budget(name, arguments):
    if budget := _current.get():
        budget.start_tool(name, arguments, _contract.get())


class BudgetCallback(BaseCallbackHandler):
    run_inline = True
    raise_error = True

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        if budget := _current.get():
            budget.start_model(run_id, messages, kwargs.get("invocation_params", {}))

    def on_llm_end(self, response, *, run_id, **kwargs):
        if budget := _current.get():
            usage = None
            for generations in response.generations:
                for generation in generations:
                    usage = getattr(getattr(generation, "message", None), "usage_metadata", None)
                    if usage:
                        break
                if usage:
                    break
            if not usage:
                raw = (response.llm_output or {}).get("token_usage", {})
                if "prompt_tokens" in raw and "completion_tokens" in raw:
                    usage = {"input_tokens": raw["prompt_tokens"], "output_tokens": raw["completion_tokens"]}
            budget.finish_model(run_id, usage)

    def on_llm_error(self, error, *, run_id, **kwargs):
        if budget := _current.get():
            budget.finish_model(run_id)


BUDGET_REPLY = "本轮咨询已达到执行预算，暂时无法继续确认结论。请缩小问题范围后重试，已提供的信息会保留。"


def guard_node(node, *, limits_factory=None, next_node=None):
    """所有执行入口共享节点级保护，直接调用Graph也不能绕过预算。"""
    async def guarded(state, config: RunnableConfig, runtime: Runtime):
        budget = (ExecutionBudget(limits_factory()) if limits_factory
                  else ExecutionBudget.restore(state["execution_budget"]))
        with budget_scope(budget, state.get("task_contract")):
            try:
                budget.check()
                async with asyncio.timeout(max(0, budget.deadline - time.time())):
                    result = await node(state, config, runtime)
                # 摘要、重排等模块可能捕获了底层异常，仍须在节点边界执行统一停止。
                budget.check()
            except (BudgetExceeded, TimeoutError):
                budget.reason = budget.reason or "本轮执行时间已用尽"
                return Command(update={
                    "fixed_reply": BUDGET_REPLY, "response_draft": "", "delivery_status": "blocked",
                    "stop_reason": budget.reason, "execution_budget": budget.snapshot(),
                }, goto="respond")
        if isinstance(result, Command):
            result.update["execution_budget"] = budget.snapshot()
        else:
            result["execution_budget"] = budget.snapshot()
            result = Command(update=result, goto=next_node)
        return result
    return guarded
