import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document
from app.evaluation.runner import EvaluationTraceCollector
from app.evaluation.remote_dataset import make_evaluation_record
from app.infra.retrieval_trace import content_fingerprint

# 包初始化的外部客户端全部替换；测试运行真实检索器和LangChain工具包装。
with patch('langchain_milvus.Milvus'), patch('mineru.MinerU'), patch('app.infra.llm.create_chat_model'):
    from app.rag.retriever import ParentChunkRetriever
from app.agents.tools import retrieve_insurance_clause


class RetrievalTraceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.retriever = object.__new__(ParentChunkRetriever)
        self.docs = [Document(id=str(i), page_content=f'片段{i}', metadata={'product_id': 2, 'parent_id': str(i)})
                     for i in range(3)]
        self.parents = [SimpleNamespace(id=str(i), product_id=2, clause_name='条款.pdf',
                                        section_path=[f'4.{i} 章节'], content=f'完整正文{i}') for i in range(3)]
        self.retriever._vector_store = Mock()
        self.retriever._vector_store.asimilarity_search = AsyncMock(return_value=self.docs)
        self.retriever._reranker = Mock()
        self.retriever._reranker.rerank_with_status = AsyncMock(
            return_value=([self.docs[2], self.docs[0]], {'status': 'applied'}))

    async def run_retriever(self, k=2):
        with patch('app.rag.retriever.AsyncSessionFactory') as factory, \
                patch('app.rag.retriever.ParentChunkRepository') as repository:
            repository.return_value.query_by_ids = AsyncMock(return_value=self.parents)
            result = await self.retriever.retrieve_with_trace('用户的检索问题', k, 2)
            return result, repository.return_value

    async def test_original_rank_selected_rank_and_parent_order_are_all_preserved(self):
        (parents, trace), repo = await self.run_retriever()
        self.assertEqual([doc['storage_id'] for doc in trace['candidates']], ['0', '1', '2'])
        self.assertEqual([doc['storage_id'] for doc in trace['reranked']], ['2', '0'])
        self.assertEqual([parent.id for parent in parents], ['2', '0'])
        self.assertEqual([doc['parent_id'] for doc in trace['parents']], ['2', '0'])
        self.assertEqual(trace['candidates'][0]['text'], '片段0')
        self.assertEqual(trace['candidates'][0]['parent_content_sha256'], content_fingerprint('完整正文0'))
        self.assertIsNone(trace['candidates'][0]['source_version'])
        repo.query_by_ids.assert_awaited_once_with(['0', '1', '2'])

    async def test_missing_parent_and_duplicate_parent_do_not_fabricate_context(self):
        self.docs[1].metadata['parent_id'] = '0'
        self.retriever._reranker.rerank_with_status.return_value = (self.docs, {'status': 'fallback'})
        self.parents = self.parents[:1]
        (parents, trace), _ = await self.run_retriever(3)
        self.assertEqual(len(parents), 1)
        self.assertEqual(len(trace['parents']), 1)
        self.assertIsNone(trace['candidates'][2]['parent_content_sha256'])
        self.assertEqual(trace['rerank']['status'], 'fallback')

    async def test_zero_k_does_not_query_or_spend_tokens(self):
        (parents, trace), _ = await self.run_retriever(0)
        self.assertEqual(parents, [])
        self.assertEqual(trace['candidates'], [])
        self.retriever._vector_store.asimilarity_search.assert_not_called()
        self.retriever._reranker.rerank_with_status.assert_not_called()

    async def test_disabled_mode_preserves_original_order_without_model_call(self):
        with patch('app.rag.retriever.settings.rag.rerank_enabled', False):
            (parents, trace), _ = await self.run_retriever(2)
        self.assertEqual([parent.id for parent in parents], ['0', '1'])
        self.assertEqual([doc['storage_id'] for doc in trace['reranked']], ['0', '1'])
        self.assertEqual(trace['rerank']['status'], 'disabled')
        self.assertIn('rerank', trace['timing_ms'])
        self.retriever._reranker.rerank_with_status.assert_not_called()

    async def test_tool_artifact_reaches_collector_but_not_model_content_or_judge_record(self):
        import app.rag as rag
        from langsmith import tracing_context
        collector = EvaluationTraceCollector()
        trace = {'schema_version': 1, 'candidates': [{'text': '只用于阶段评分'}]}
        with tracing_context(enabled=False), patch.object(
                rag.retriever, 'retrieve_with_trace', new=AsyncMock(return_value=([self.parents[0]], trace))):
            message = await retrieve_insurance_clause.ainvoke(
                {'name': 'retrieve_insurance_clause', 'args': {'query': '问题', 'k': 2, 'product_id': 2},
                 'id': 'tool-call', 'type': 'tool_call'}, config={'callbacks': [collector]})
        self.assertEqual(message.artifact['retrieval_trace'], trace)
        self.assertNotIn('只用于阶段评分', str(message.content))
        tool = next(iter(collector.tools.values()))
        self.assertEqual(tool['retrieval_trace'], trace)
        record = make_evaluation_record(['问题'], {'turns': [{'answer': '回复', 'done': True, 'tools': [tool]}]})
        self.assertNotIn('retrieval_trace', record['conversation'][0]['tools'][0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
