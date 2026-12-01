"""固定证据单元驱动的检索评分，不调用模型，不以答案文本推测检索排名。"""

import hashlib
import json
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.infra.retrieval_trace import normalize_evidence

DEFAULT_GOLD_PATH = Path(__file__).resolve().parents[2] / "data/evaluation/insurance_rag_evidence_v1.json"


class EvidenceUnit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    unit_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    section_number: str = Field(pattern=r"^\d+(?:\.\d+)+$")
    # 每组是可接受的等价原文片段；组与组之间必须全部匹配。
    term_groups: list[list[str]] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_terms(self):
        if any(not group or any(not term.strip() for term in group) for group in self.term_groups):
            raise ValueError("证据词组及候选片段不得为空")
        return self


class RetrievalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str = Field(min_length=1)
    turn: int = Field(ge=1)
    product_id: int = Field(gt=0)
    clause_name: str = Field(min_length=1)
    source_version: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    pdf_page: int = Field(ge=1)
    verified_parent_fingerprints: list[str] = Field(min_length=1)
    evidence_units: list[EvidenceUnit] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_units(self):
        if len({unit.unit_id for unit in self.evidence_units}) != len(self.evidence_units):
            raise ValueError("同题证据单元ID不能重复")
        if any(not re.fullmatch(r"sha256:[0-9a-f]{64}", item) for item in self.verified_parent_fingerprints):
            raise ValueError("章节正文指纹必须是sha256")
        return self


class RetrievalGold(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str
    annotation_note: str
    candidate_k: int = Field(default=10, ge=1)
    reranked_k: int = Field(default=5, ge=1)
    cases: list[RetrievalCase] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_cases(self):
        if len({case.case_id for case in self.cases}) != len(self.cases):
            raise ValueError("检索金标准case_id不能重复")
        return self


def load_retrieval_gold(path=DEFAULT_GOLD_PATH):
    return RetrievalGold.model_validate_json(Path(path).read_text(encoding="utf-8-sig"))


def gold_fingerprint(gold):
    value = json.dumps(gold.model_dump(), ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(value).hexdigest()


def matched_units(document, case):
    """产品、文件名、章节正文版本及本片段文本均满足时才计入命中。"""
    if (str(document.get("product_id")) != str(case.product_id)
            or document.get("clause_name") != case.clause_name
            or document.get("parent_content_sha256") not in case.verified_parent_fingerprints
            or document.get("source_version") not in (None, case.source_version)):
        return set()
    sections = set()
    for heading in document.get("section_path", []):
        match = re.match(r"^\s*(\d+(?:\.\d+)+)(?:\s|$)", heading)
        if match:
            sections.add(match[1])
    text = normalize_evidence(document.get("text", ""))
    return {unit.unit_id for unit in case.evidence_units
            if unit.section_number in sections and all(
                any(normalize_evidence(term) in text for term in group) for group in unit.term_groups)}


def ranked_metrics(documents, case, k):
    matches = [matched_units(doc, case) for doc in documents[:k]]
    covered = set().union(*matches) if matches else set()
    first = next((index + 1 for index, units in enumerate(matches) if units), None)
    return {"hit": int(bool(covered)), "reciprocal_rank": 1 / first if first else 0,
            "evidence_coverage": len(covered) / len(case.evidence_units),
            "matched_unit_ids": sorted(covered), "returned_count": len(matches)}


class RetrievalEvaluator:
    def __init__(self, gold):
        self.gold = gold
        self.cases = {case.case_id: case for case in gold.cases}

    def evaluate(self, inputs, outputs, reference_outputs):
        case = self.cases.get((reference_outputs or {}).get("case_id"))
        if case is None:
            return {"results": []}
        turns = (outputs or {}).get("turns", [])
        tools = turns[case.turn - 1].get("tools", []) if len(turns) >= case.turn else []
        calls = [tool for tool in tools if tool.get("name") == "retrieve_insurance_clause"]
        traces = [tool.get("retrieval_trace") for tool in calls if not tool.get("error")]
        complete = bool(calls) and len(traces) == len(calls) and all(
            isinstance(trace, dict) and trace.get("schema_version") == 1
            and all(isinstance(trace.get(key), list) for key in ["candidates", "reranked", "parents"])
            for trace in traces)
        scores = [{"key": "rag_trace_complete", "score": int(complete),
                   "comment": "只在标注轮次核查所有条款工具的阶段记录；缺少记录不从答案反推排名。"}]
        if not complete:
            # 旧报告与失败调用不冒充空召回；先暴露记录缺失，不让缺失变成假成绩。
            return {"results": scores}
        details = []
        for trace in traces:
            same_product = str(trace.get("product_id")) == str(case.product_id)
            detail = {"retrieval_id": trace.get("retrieval_id"), "query": trace.get("query"),
                      "rerank": trace.get("rerank"), "requested_k": trace.get("requested_k")}
            for stage, k in [("candidates", self.gold.candidate_k), ("reranked", self.gold.reranked_k)]:
                detail[stage] = ranked_metrics(trace[stage] if same_product else [], case, k)
            detail["parents"] = trace["parents"] if same_product else []
            details.append(detail)
        for stage, k in [("candidates", self.gold.candidate_k), ("reranked", self.gold.reranked_k)]:
            for name, metric in [("hit", "hit"), ("mrr", "reciprocal_rank"),
                                 ("evidence_coverage", "evidence_coverage")]:
                score = sum(item[stage][metric] for item in details) / len(details)
                scores.append({"key": f"rag_{stage}_{name}_at_{k}", "score": score,
                               "comment": json.dumps({"aggregation": "本题标注轮次所有检索调用的算术平均，不择优挑选",
                                                      "calls": [{"retrieval_id": item["retrieval_id"], **item[stage]}
                                                                for item in details]}, ensure_ascii=False)})
        parents = [doc for item in details for doc in item["parents"]]
        covered = set().union(*(matched_units(doc, case) for doc in parents)) if parents else set()
        scores.append({"key": "rag_final_evidence_coverage", "score": len(covered) / len(case.evidence_units),
                       "comment": json.dumps({"matched_unit_ids": sorted(covered),
                                              "required_units": len(case.evidence_units),
                                              "scope": "实际返回父块的必需证据单元覆盖率；不是全库相关文档召回率或回答正确率"},
                                             ensure_ascii=False)})
        return {"results": scores}
