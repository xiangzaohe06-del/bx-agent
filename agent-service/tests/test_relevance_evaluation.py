import copy
import json
import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from app.evaluation.relevance import RelevanceEvaluator, answer_segments, context_packet, rubric_fingerprint
from app.evaluation.retrieval import load_retrieval_gold
from app.evaluation.model_judge import normalize_quote


class RelevanceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.gold = load_retrieval_gold()
        self.case = next(c for c in self.gold.cases if c.case_id == 'rag_waiting')
        self.context = Mock(ainvoke=AsyncMock(side_effect=self.context_response))
        self.answer = Mock(ainvoke=AsyncMock(side_effect=self.answer_response))
        self.evaluator = RelevanceEvaluator(self.gold, self.context, self.answer, 'fake-judge')
        self.inputs = {'messages': ['等待期多久？']}
        self.outputs = {'error': None, 'turns': [{'answer': '等待期180日。', 'done': True,
            'tools': [{'name': 'retrieve_insurance_clause', 'error': False, 'retrieval_trace': self.trace()}]}]}
        self.reference = {'case_id': 'rag_waiting'}

    def doc(self, text):
        return {'product_id': self.case.product_id, 'clause_name': self.case.clause_name,
                'section_path': ['2.3.1 等待期'], 'text': text}

    def trace(self):
        return {'schema_version': 1, 'candidates': [self.doc('等待期180日'), self.doc('现金价值说明')],
                'reranked': [self.doc('等待期180日')], 'parents': [self.doc('完整等待期条款180日')]}

    def context_response(self, messages):
        # 模拟评委，仅验证程序如何处理判定；不表示真实模型能正确判断语义。
        payload = json.loads(messages[1]['content'])
        return {'documents': [{'document_id': doc['document_id'], 'relevant': '等待期' in doc['text'],
                               'quote': doc['text'] if '等待期' in doc['text'] else None,
                               'reason': '模拟相关性判断'} for doc in payload['documents']]}

    def answer_response(self, messages):
        payload = json.loads(messages[1]['content'])
        return {'segments': [{'segment_id': segment['segment_id'], 'quote': segment['text'],
            'verdict': 'neutral' if segment['text'] in ['您好！', '谢谢。'] else
                       'off_topic' if '信用卡' in segment['text'] else 'direct',
            'reason': '模拟逐段判断'} for segment in payload['segments']]}

    async def scores(self):
        result = await self.evaluator.evaluate(self.inputs, self.outputs, self.reference)
        return {r['key']: r['score'] for r in result['results']}, result

    async def test_scores_each_context_stage_separately(self):
        scores, _ = await self.scores()
        self.assertEqual(scores['rag_candidates_context_precision_at_10'], 0.5)
        self.assertEqual(scores['rag_reranked_context_precision_at_5'], 1)
        self.assertEqual(scores['rag_final_context_precision'], 1)
        self.assertEqual(scores['rag_answer_relevance'], 1)
        self.assertEqual(scores['rag_relevance_judge_complete'], 1)

    async def test_duplicate_contexts_do_not_inflate_precision_or_judge_requests(self):
        trace = self.outputs['turns'][0]['tools'][0]['retrieval_trace']
        trace['candidates'] = [self.doc('等待期180日')] * 4 + [self.doc('现金价值说明')]
        scores, _ = await self.scores()
        self.assertEqual(scores['rag_candidates_context_precision_at_10'], 0.5)
        self.context.ainvoke.assert_awaited_once()
        payload = json.loads(self.context.ainvoke.call_args.args[0][1]['content'])
        self.assertEqual(len(payload['documents']), 3)

    async def test_long_irrelevant_expansion_is_weighted_by_length(self):
        self.outputs['turns'][0]['answer'] += '推荐信用卡办理及优惠活动' * 10 + '。'
        scores, _ = await self.scores()
        segments = answer_segments(self.outputs['turns'][0]['answer'])
        expected = len(normalize_quote(segments[0]['text'])) / sum(len(normalize_quote(s['text'])) for s in segments)
        self.assertAlmostEqual(scores['rag_answer_relevance'], expected)
        self.assertLess(scores['rag_answer_relevance'], 0.1)

    async def test_wrong_fact_can_still_be_on_topic(self):
        self.outputs['turns'][0]['answer'] = '等待期90日。'
        scores, _ = await self.scores()
        self.assertEqual(scores['rag_answer_relevance'], 1)

    async def test_wrong_product_overrides_model_relevant_vote(self):
        trace = self.outputs['turns'][0]['tools'][0]['retrieval_trace']
        for documents in [trace['candidates'], trace['reranked'], trace['parents']]:
            for doc in documents:
                doc['product_id'] = 999
        scores, _ = await self.scores()
        self.assertEqual(scores['rag_reranked_context_precision_at_5'], 0)
        self.assertEqual(scores['rag_final_context_precision'], 0)

    async def test_multiple_queries_are_averaged_not_selected_for_best_score(self):
        trace = self.outputs['turns'][0]['tools'][0]['retrieval_trace']
        trace['candidates'] = [self.doc('等待期180日')]
        second = {'schema_version': 1, 'candidates': [self.doc('现金价值说明')],
                  'reranked': [self.doc('现金价值说明')], 'parents': [self.doc('现金价值说明')]}
        self.outputs['turns'][0]['tools'].append({'name': 'retrieve_insurance_clause', 'retrieval_trace': second})
        scores, _ = await self.scores()
        self.assertEqual(scores['rag_candidates_context_precision_at_10'], 0.5)
        self.assertEqual(scores['rag_reranked_context_precision_at_5'], 0.5)
        self.assertEqual(scores['rag_final_context_precision'], 0.5)

    async def test_actual_empty_retrieval_is_zero_without_spending_on_context_judge(self):
        self.outputs['turns'][0]['tools'][0]['retrieval_trace'] = {
            'schema_version': 1, 'candidates': [], 'reranked': [], 'parents': []}
        scores, _ = await self.scores()
        self.context.ainvoke.assert_not_called()
        self.assertEqual(scores['rag_final_context_precision'], 0)
        self.assertEqual(scores['rag_context_relevance_complete'], 1)

    async def test_missing_trace_is_unknown_not_zero_precision(self):
        self.outputs['turns'][0]['tools'][0].pop('retrieval_trace')
        scores, _ = await self.scores()
        self.assertEqual(scores['rag_context_relevance_complete'], 0)
        self.assertNotIn('rag_final_context_precision', scores)
        self.assertEqual(scores['rag_answer_relevance'], 1)

    async def test_relevant_context_requires_real_quote(self):
        def fake(messages):
            result = self.context_response(messages)
            result['documents'][0]['quote'] = '不存在的引文'
            return result
        self.context.ainvoke.side_effect = fake
        scores, _ = await self.scores()
        self.assertEqual(scores['rag_context_relevance_complete'], 0)
        self.assertNotIn('rag_candidates_context_precision_at_10', scores)

    async def test_missing_duplicate_or_invented_document_id_is_rejected(self):
        for mode in ['missing', 'duplicate', 'invented']:
            def fake(messages):
                result = self.context_response(messages)
                docs = result['documents']
                if mode == 'missing': docs.pop()
                if mode == 'duplicate': docs.append(dict(docs[0]))
                if mode == 'invented': docs[0]['document_id'] = 'invented'
                return result
            self.context.ainvoke.side_effect = fake
            scores, _ = await self.scores()
            self.assertEqual(scores['rag_context_relevance_complete'], 0)
            self.assertNotIn('rag_final_context_precision', scores)

    async def test_no_cherry_picking_of_answer_sentences(self):
        self.outputs['turns'][0]['answer'] += '信用卡营销内容。'
        def fake(messages):
            result = self.answer_response(messages)
            result['segments'].pop()
            return result
        self.answer.ainvoke.side_effect = fake
        scores, _ = await self.scores()
        self.assertNotIn('rag_answer_relevance', scores)
        self.assertEqual(scores['rag_relevance_judge_complete'], 0)

    async def test_partial_or_fake_answer_quote_is_rejected(self):
        def fake(messages):
            result = self.answer_response(messages)
            result['segments'][0]['quote'] = '180日'
            return result
        self.answer.ainvoke.side_effect = fake
        scores, _ = await self.scores()
        self.assertNotIn('rag_answer_relevance', scores)

    async def test_duplicate_or_invented_answer_segment_is_rejected(self):
        for mode in ['duplicate', 'invented']:
            def fake(messages):
                result = self.answer_response(messages)
                if mode == 'duplicate': result['segments'].append(dict(result['segments'][0]))
                if mode == 'invented': result['segments'][0]['segment_id'] = 'invented'
                return result
            self.answer.ainvoke.side_effect = fake
            scores, _ = await self.scores()
            self.assertNotIn('rag_answer_relevance', scores)

    async def test_answer_budget_prevents_large_requests(self):
        self.outputs['turns'][0]['answer'] = '等待期。' * 81
        scores, _ = await self.scores()
        self.answer.ainvoke.assert_not_called()
        self.assertEqual(scores['rag_relevance_judge_complete'], 0)

    async def test_neutral_only_answer_does_not_receive_perfect_relevance(self):
        self.outputs['turns'][0]['answer'] = '您好！谢谢。'
        scores, _ = await self.scores()
        self.assertEqual(scores['rag_answer_relevance_available'], 0)
        self.assertNotIn('rag_answer_relevance', scores)

    async def test_reference_and_answer_do_not_leak_into_context_judge(self):
        await self.scores()
        context = json.loads(self.context.ainvoke.call_args.args[0][1]['content'])
        answer = json.loads(self.answer.ainvoke.call_args.args[0][1]['content'])
        self.assertEqual(set(context), {'question', 'target', 'documents'})
        self.assertEqual(set(answer), {'question', 'segments'})

    async def test_later_turn_cannot_supply_missing_context(self):
        old = copy.deepcopy(self.outputs['turns'][0])
        self.outputs['turns'][0]['tools'] = []
        self.outputs['turns'].append(old)
        scores, _ = await self.scores()
        self.context.ainvoke.assert_not_called()
        self.assertEqual(scores['rag_context_relevance_complete'], 0)

    async def test_context_budget_prevents_large_requests(self):
        self.outputs['turns'][0]['tools'][0]['retrieval_trace']['parents'][0]['text'] = 'x' * 60001
        scores, _ = await self.scores()
        self.context.ainvoke.assert_not_called()
        self.assertEqual(scores['rag_context_relevance_complete'], 0)

    async def test_judge_error_is_not_quality_zero_or_secret_disclosure(self):
        self.context.ainvoke.side_effect = TimeoutError('private-value')
        scores, result = await self.scores()
        self.assertNotIn('rag_final_context_precision', scores)
        self.assertEqual(scores['rag_relevance_judge_complete'], 0)
        self.assertNotIn('private-value', json.dumps(result))

    async def test_judge_timeout_does_not_retry(self):
        import asyncio
        async def blocked(*args):
            await asyncio.Event().wait()
        self.context.ainvoke.side_effect = blocked
        self.evaluator.timeout_seconds = 0.01
        scores, _ = await self.scores()
        self.assertEqual(scores['rag_relevance_judge_complete'], 0)
        self.context.ainvoke.assert_awaited_once()

    async def test_usage_is_separate_from_agent_usage(self):
        for judge, responder in [(self.context, self.context_response), (self.answer, self.answer_response)]:
            def wrapped(messages, responder=responder):
                return {'parsed': responder(messages), 'parsing_error': None,
                        'raw': SimpleNamespace(usage_metadata={'input_tokens': 100, 'output_tokens': 10})}
            judge.ainvoke.side_effect = wrapped
        _, result = await self.scores()
        final = next(r for r in result['results'] if r['key'] == 'rag_relevance_judge_complete')
        usage = json.loads(final['comment'])['judge_usage']
        self.assertEqual(usage['calls'], 2)
        self.assertEqual(usage['input_tokens'], 200)
        self.assertNotIn('usage', self.outputs)

    async def test_non_applicable_or_failed_cases_do_not_spend(self):
        result = await self.evaluator.evaluate(self.inputs, self.outputs, {'case_id': 'followup_known'})
        self.assertEqual(result, {'results': []})
        self.outputs['turns'][0]['done'] = False
        scores, _ = await self.scores()
        self.assertEqual(scores, {'rag_relevance_judge_complete': 0})
        self.context.ainvoke.assert_not_called()
        self.answer.ainvoke.assert_not_called()

    async def test_sdk_accepts_async_relevance_scores(self):
        from langsmith import tracing_context
        from langsmith.evaluation import run_evaluator
        from uuid import uuid4
        adapter = run_evaluator(self.evaluator.evaluate)
        run = SimpleNamespace(id=uuid4(), inputs=self.inputs, outputs=self.outputs)
        example = SimpleNamespace(inputs=self.inputs, outputs=self.reference, attachments={})
        with tracing_context(enabled=False):
            result = await adapter.aevaluate_run(run, example)
        self.assertEqual(len(result['results']), 7)


class RelevanceConfigurationTests(unittest.TestCase):
    def test_factory_has_explicit_model_and_no_retry(self):
        with patch('langchain_openai.ChatOpenAI') as model:
            evaluator = RelevanceEvaluator.from_settings(load_retrieval_gold(), 'judge-only', 45)
        self.assertEqual(evaluator.model_name, 'judge-only')
        self.assertEqual(model.call_args.kwargs['max_retries'], 0)
        self.assertEqual(model.call_args.kwargs['timeout'], 45)
        self.assertEqual(len(rubric_fingerprint()), 64)

    def test_default_cli_is_free_of_new_relevance_judge_calls(self):
        from scripts.evaluate_langsmith import arguments
        with patch.object(sys, 'argv', ['evaluate_langsmith.py', '--dataset-name', 'test']):
            args = arguments()
        self.assertFalse(args.relevance_eval)


if __name__ == '__main__':
    unittest.main(verbosity=2)
