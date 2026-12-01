from decimal import Decimal
from typing import TYPE_CHECKING

from langchain.tools import tool
from fastapi.encoders import jsonable_encoder

from app.infra.database import AsyncSessionFactory
from app.modules.product.models import Product
from app.modules.product.service import ProductService
from app.harness.evidence import tool_execution, register_products, register_clauses
if TYPE_CHECKING:
    from app.rag.models import ParentChunk


@tool(response_format="content_and_artifact")
async def query_candidate_products(
    categories: list[str],
    premium_min: Decimal | None = None,
    limit_per_category: int = 5
):
    """
    根据险种和保费条件查询可用于推荐的候选保险产品。当用户咨询具体保险产品或需要保险产品推荐时使用。

    Args:
        categories: 产品分类列表，可选值为 medical、critical_illness、life、accident。
        premium_min: 最低保费上限，可选参数，只返回最低保费小于该值的产品。
        limit_per_category: 每个险种最多返回的产品数量，可选参数，默认5。
    """

    with tool_execution("query_candidate_products", {
        "categories": categories, "premium_min": str(premium_min) if premium_min is not None else None,
        "limit_per_category": limit_per_category,
    }) as execution:
        async with AsyncSessionFactory() as session:
            service = ProductService(session)
            products: list[Product] = await service.list_candidates(
                categories, premium_min, limit_per_category
            )
            data = jsonable_encoder(products)
            evidence = register_products(execution, data)
            # 模型看到可引用ID，完整账本由工具代码独立保存。
            return [{**product, "evidence_id": item["evidence_id"]}
                    for product, item in zip(data, evidence)], {"evidence": evidence}

@tool(response_format="content_and_artifact")
async def retrieve_insurance_clause(
    query: str,
    k: int,
    product_id: int
):
    """查询指定保险产品的条款内容。

    Args:
        query: 需要从保险条款中查询的问题。
        k: 返回的文档的数量
        product_id: 保险产品ID。
    """

    # 1.导入Retriever
    with tool_execution("retrieve_insurance_clause", {
        "query": query, "k": k, "product_id": product_id,
    }) as execution:
        from app.rag import retriever

        chunks, trace = await retriever.retrieve_with_trace(query, k, product_id)
        evidence = register_clauses(execution, chunks)
        results = [
            f"evidence_id: {item['evidence_id']}\nproduct_id: {item['product_id']}\n"
            f"section_path: {item['section_path']}\n content:{item['text']}"
            for item in evidence
        ]
        # 原有阶段Trace保持独立，模型不接收召回候选或评分标准。
        return results, {"retrieval_trace": trace, "evidence": evidence}
