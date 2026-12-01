from langchain_milvus import Milvus

from app.infra.database import AsyncSessionFactory
from app.infra.reranker import ChatModelReranker
from app.infra.retrieval_trace import child_record, parent_record
from uuid import uuid4
from time import perf_counter
from app.core.config import settings
from .repository import ParentChunkRepository


class ParentChunkRetriever:

    MAX_CANDIDATES = 10

    def __init__(self, vector_store: Milvus):
        self._vector_store = vector_store
        self._reranker = ChatModelReranker()

    async def retrieve(self, query: str, k: int, product_id: int):
        parents, _ = await self.retrieve_with_trace(query, k, product_id)
        return parents

    async def retrieve_with_trace(self, query: str, k: int, product_id: int):
        started = perf_counter()
        trace = {
            "schema_version": 1, "retrieval_id": str(uuid4()),
            "query": query, "product_id": product_id, "requested_k": k,
            "candidate_limit": self.MAX_CANDIDATES, "selected_limit": max(0, min(k, self.MAX_CANDIDATES)),
            "candidates": [], "reranked": [], "parents": [],
            "rerank": {"status": "skipped_empty"},
            "source_version_note": "旧索引没有PDF版本字段；记录章节正文指纹，不冒充整份PDF的版本校验。",
        }
        if k <= 0:
            trace["timing_ms"] = {"retrieval": 0, "rerank": 0, "total": 0}
            return [], trace
        k = min(k, self.MAX_CANDIDATES)
        # 1.仅在 Milvus 中做混合召回，不调用其云端重排服务。
        child_chunks = await self._vector_store.asimilarity_search(
            query,
            k=self.MAX_CANDIDATES,
            expr=f"product_id == {product_id}",
        )

        # 2.由 Python 调用百炼聊天模型重排，复用项目中的 Key 和模型配置。
        retrieved = perf_counter()
        if settings.rag.rerank_enabled:
            selected, trace["rerank"] = await self._reranker.rerank_with_status(query, child_chunks, k)
        else:
            selected, trace["rerank"] = child_chunks[:k], {"status": "disabled"}
        ranked = perf_counter()

        # 2.从子块中拿到parent_id，并且去重
        parent_ids = list(
            dict.fromkeys(
                str(child.metadata["parent_id"]) for child in selected
                if child.metadata.get("parent_id")
            )
        )
        # 一次读取所有候选对应父块，补齐原始子块的真实章节和文档标识。
        candidate_parent_ids = list(dict.fromkeys(
            str(child.metadata["parent_id"]) for child in child_chunks if child.metadata.get("parent_id")
        ))

        # 3.查询父块
        async with AsyncSessionFactory() as session:
            repo = ParentChunkRepository(session)
            parents = await repo.query_by_ids(candidate_parent_ids) if candidate_parent_ids else []


        # 4.把parents按照检索回来的顺序排序

        # 4.1.把parents变成一个字典，key是parent_id，值是parent
        parent_id_dict = {
            str(parent.id): parent
            for parent in parents
        }

        def record_children(documents):
            return [child_record(child, index + 1, parent_id_dict.get(str(child.metadata.get("parent_id", ""))))
                    for index, child in enumerate(documents)]

        trace["candidates"] = record_children(child_chunks)
        trace["reranked"] = record_children(selected)

        # 4.2.遍历parent_ids，逐一找到parent，放到列表中
        parent_chunks = [
            parent_id_dict[id]
            for id in parent_ids
            if id in parent_id_dict
        ]

        trace["parents"] = [parent_record(parent, index + 1) for index, parent in enumerate(parent_chunks)]
        trace["timing_ms"] = {"retrieval": round((retrieved - started) * 1000, 3),
                              "rerank": round((ranked - retrieved) * 1000, 3),
                              "total": round((perf_counter() - started) * 1000, 3)}
        return parent_chunks, trace
