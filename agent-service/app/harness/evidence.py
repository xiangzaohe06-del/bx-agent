"""证据仅由工具执行代码登记，不能从模型返回的sources或messages中导入。"""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from uuid import uuid4

from app.infra.retrieval_trace import content_fingerprint
from .budget import check_tool_budget


@dataclass
class EvidenceLedger:
    turn_id: str
    task_id: str
    evidence: list[dict] = field(default_factory=list)
    observations: list[dict] = field(default_factory=list)


_ledger: ContextVar[EvidenceLedger | None] = ContextVar("insurance_evidence_ledger", default=None)


@contextmanager
def evidence_scope(turn_id: str, task_id: str):
    ledger = EvidenceLedger(turn_id, task_id)
    token = _ledger.set(ledger)
    try:
        yield ledger
    finally:
        _ledger.reset(token)


@contextmanager
def tool_execution(name: str, arguments: dict):
    """任务内并行工具共享账本，不同请求通过ContextVar隔离。"""
    check_tool_budget(name, arguments)
    ledger = _ledger.get()
    observation = {
        "call_id": str(uuid4()), "tool": name, "arguments": arguments,
        "status": "error", "evidence_ids": [],
    }
    if ledger:
        observation.update(turn_id=ledger.turn_id, task_id=ledger.task_id)
        ledger.observations.append(observation)
    try:
        yield observation
    except BaseException:
        # 不保存第三方异常正文；取消和工具异常均不会生成成功证据。
        raise
    else:
        observation["status"] = "ok" if observation["evidence_ids"] else "empty"


def register_evidence(observation: dict, *, kind: str, product_id: int | None,
                      text: str, **metadata) -> dict:
    ledger = _ledger.get()
    record = {
        **metadata, "evidence_id": "ev-" + str(uuid4()),
        "turn_id": ledger.turn_id if ledger else None,
        "task_id": ledger.task_id if ledger else None,
        "call_id": observation["call_id"], "tool": observation["tool"],
        "kind": kind, "product_id": product_id, "text": text,
        "content_sha256": content_fingerprint(text),
    }
    observation["evidence_ids"].append(record["evidence_id"])
    if ledger:
        ledger.evidence.append(record)
    return record


def register_products(observation: dict, products: list[dict]) -> list[dict]:
    return [register_evidence(
        observation, kind="catalog", product_id=product["id"],
        text=json.dumps(product, ensure_ascii=False, sort_keys=True),
    ) for product in products]


def register_clauses(observation: dict, chunks) -> list[dict]:
    records = []
    for chunk in chunks:
        # 防止索引/父块关联错误把其他产品正文登记为目标产品的依据。
        if chunk.product_id != observation["arguments"]["product_id"]:
            raise ValueError("检索返回的产品与查询产品不一致")
        if not chunk.content.strip():
            continue
        records.append(register_evidence(
            observation, kind="clause", product_id=chunk.product_id, text=chunk.content,
            parent_id=str(chunk.id), clause_name=chunk.clause_name,
            section_path=list(chunk.section_path),
        ))
    return records


def validate_worker(result, ledger: EvidenceLedger, *, requires_clause: bool) -> list[str]:
    """格式校验不能替代事实支持校验；这里先验证实际执行及引用的完整性。"""
    if result.status != "completed":
        return []
    successful_calls = {o["call_id"] for o in ledger.observations if o["status"] == "ok"}
    available = {e["evidence_id"]: e for e in ledger.evidence if e["call_id"] in successful_calls}
    errors = []
    if not ledger.observations:
        errors.append("未执行业务工具，不能仅凭sources声称查询完成")
    if not result.evidence_ids and available:
        errors.append("完成结果未引用实际工具证据ID")
    if any(key not in available for key in result.evidence_ids):
        errors.append("引用了不存在、非本任务或执行失败的证据ID")
    if requires_clause and not any(
        available[key]["kind"] == "clause" for key in result.evidence_ids if key in available
    ):
        errors.append("本轮条款任务缺少有效条款证据")
    if ledger.observations and not any(o["status"] in {"ok", "empty"} for o in ledger.observations):
        errors.append("工具执行失败，不能声称查询完成")
    return errors
