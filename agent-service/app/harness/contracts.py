"""由程序编译本轮目标和验收规则；模型不能删掉用户的原始请求。"""

import copy
import re


BUSINESS_TOOLS = ["query_candidate_products", "retrieve_insurance_clause"]
CLAUSE_TOPICS = ["等待期", "犹豫期", "宽限期", "免责", "保障责任", "赔付条件", "免赔额", "续保条件", "条款"]


def build_contract(request: str, turn_id: str, fact_updates: list[dict], fact_issues: list[str]):
    requirements = []
    fields = list(dict.fromkeys(u["field"] for u in fact_updates))
    if fields:
        requirements.append({"id": "user_facts", "kind": "facts_update", "description": "更新并保留用户事实：" + "、".join(fields)})
    sections = re.split(r"[，,。；;\n]|但是|但还", request)
    lookup_sections = [section for section in sections if not re.search(
        r"(?:不(?:要)?|别|无需|不用|暂不)(?:需要)?(?:查询|查|解释|了解)|(?:条款|等待期)(?:不用查|不需要查)", section)]
    topics = [topic for topic in CLAUSE_TOPICS if any(topic in section for section in lookup_sections)]
    # 有具体主题时，“条款”仅为来源要求，不重复生成一项任务。
    if len(topics) > 1 and "条款" in topics:
        topics.remove("条款")
    for i, topic in enumerate(topics, 1):
        targets = [int(value) for section in lookup_sections if topic in section
                   for value in re.findall(r"(?:产品\s*ID|product_id)\s*[:：=为是]?\s*(\d+)", section, re.I)]
        requirements.append({"id": f"clause_{i}", "kind": "clause_lookup",
                             "description": "回答本轮关于“" + topic + "”的问题",
                             "target_product_ids": list(dict.fromkeys(targets))})
    catalog_requested = (re.search(r"推荐|筛选", request)
                         or ((not topics or re.search(r"保费|价格|候选产品", request))
                             and re.search(r"比较|对比|查询产品|查产品", request)))
    if catalog_requested and not re.search(r"不(?:要|用|需)?推荐|先不推荐", request):
        requirements.append({"id": "products", "kind": "catalog_lookup", "description": "按用户请求查询或比较产品"})
    product_ids = [int(value) for value in re.findall(r"(?:产品\s*ID|product_id)\s*[:：=为是]?\s*(\d+)", request, re.I)]
    return {
        "version": 1, "turn_id": turn_id, "original_request": request,
        "requirements": requirements, "fact_issues": fact_issues,
        "target_product_ids": list(dict.fromkeys(product_ids)),
        "requires_clause_evidence": bool(topics), "route": "pending",
        "allowed_tools": BUSINESS_TOOLS if topics else [],
        "acceptance_rules": ["事实采用用户最新明确值", "逐项覆盖本轮请求", "产品事实须有对应来源", "未确认内容不得补全"],
    }


def route_contract(contract: dict, route: str, *, requires_clause=False):
    result = copy.deepcopy(contract)
    result["route"] = route
    result["requires_clause_evidence"] |= requires_clause
    result["allowed_tools"] = BUSINESS_TOOLS if route == "recommendation_plan" else []
    if requires_clause and not any(r["kind"] == "clause_lookup" for r in result["requirements"]):
        result["requirements"].append({"id": "clause_requested", "kind": "clause_lookup",
                                       "description": result["original_request"]})
    if route == "recommendation_plan" and not any(
        r["kind"] in {"clause_lookup", "catalog_lookup", "business_lookup"} for r in result["requirements"]
    ):
        result["requirements"].append({"id": "business_request", "kind": "business_lookup",
                                       "description": result["original_request"]})
    return result


def check_contract(contract, review, evidence, turn_id, observations=()):
    required = {r["id"]: r for r in contract.get("requirements", [])}
    reports = review.requirements
    if len(reports) != len(required) or {r.requirement_id for r in reports} != set(required):
        return ["任务契约中的要求未逐项核查或存在重复项"]
    available = {e["evidence_id"]: e for e in evidence if e.get("turn_id") == turn_id}
    errors = []
    for report in reports:
        item = required[report.requirement_id]
        if report.verdict == "no_results":
            if item["kind"] not in {"clause_lookup", "catalog_lookup", "business_lookup"}:
                errors.append("用户事实更新不能用工具空结果代替验收")
                continue
            expected_tool = ("retrieve_insurance_clause" if item["kind"] == "clause_lookup"
                             else "query_candidate_products")
            empty = [o for o in observations if o.get("turn_id") == turn_id
                     and o["tool"] == expected_tool and o["status"] == "empty"]
            targets = set(item.get("target_product_ids") or contract.get("target_product_ids", []))
            target_ok = (expected_tool != "retrieve_insurance_clause" or not targets
                         or targets.issubset({o["arguments"].get("product_id") for o in empty}))
            if not empty or not target_ok or not review.no_business_claims:
                errors.append("缺少对应工具的真实空结果，不能声称本次未查到")
            continue
        if report.verdict != "satisfied":
            # 必要追问可结束本轮，但不能夹带未获证实的产品事实。
            if report.verdict == "needs_user_input" and review.no_business_claims:
                continue
            errors.append("本轮要求尚未完成：" + item["description"])
            continue
        kind = item["kind"]
        if kind in {"clause_lookup", "catalog_lookup"}:
            expected = "clause" if kind == "clause_lookup" else "catalog"
            sources = [available[key] for key in report.evidence_ids if key in available]
            if not sources or any(available.get(key, {}).get("kind") != expected for key in report.evidence_ids):
                errors.append("本轮要求缺少对应类型的真实证据：" + item["description"])
            targets = set(item.get("target_product_ids") or contract.get("target_product_ids", []))
            if targets and not targets.issubset({s["product_id"] for s in sources}):
                errors.append("任务契约的目标产品未全部取得依据")
    return list(dict.fromkeys(errors))
