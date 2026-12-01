import json
import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from app.evaluation.generation import GenerationEvaluator, grounding_packet, rubric_fingerprint
from app.evaluation.retrieval import load_retrieval_gold


class GenerationEvaluationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.gold = load_retrieval_gold()
        self.case = next(c for c in self.gold.cases if c.case_id == 'rag_waiting')
        self.faith = AsyncMock()
        self.correct = AsyncMock()
        self.evaluator = GenerationEvaluator(self.gold, self.faith, self.correct, 'fake-judge')
        self.inputs = {'messages': ['等待期多久，从何时起算？']}
        self.answer = '等待期180日，自本合同生效日或最后复效日，以较迟者为准起算。'
        self.outputs = {'error': None, 'turns': [{'done': True, 'answer': self.answer, 'tools': [
            {'name': 'retrieve_insurance_clause', 'error': False, 'output': self.answer}]}]}
        self.reference = {'case_id': 'rag_waiting', 'forbidden_claims': '不能把90日说成等待期'}
        self.faith.ainvoke.return_value = {'claims': [
            {'claim': '等待期180日', 'verdict': 'supported', 'evidence_id': 'tool-1',
             'quote': '等待期180日', 'reason': '实际材料支持'},
            {'claim': '自本合同生效日或最后复效日，以较迟者为准起算', 'verdict': 'supported',
             'evidence_id': 'tool-1', 'quote': '自本合同生效日或最后复效日，以较迟者为准起算',
             'reason': '起算条件有依据'}]}
        self.correct.ainvoke.return_value = {'criteria': [
            {'criterion_id': u.unit_id, 'verdict': 'met', 'reason': '包含必要事实',
             'quote': '等待期180日' if u.unit_id == 'waiting_duration' else '以较迟者为准'}
            for u in self.case.evidence_units], 'violations': []}

    async def scores(self):
        result = await self.evaluator.evaluate(self.inputs, self.outputs, self.reference)
        return {r['key']: r['score'] for r in result['results']}, result

    async def test_supported_complete_answer_passes_both_dimensions(self):
        scores, _ = await self.scores()
        self.assertEqual(scores['rag_faithfulness'], 1)
        self.assertEqual(scores['rag_required_fact_coverage'], 1)
        self.assertEqual(scores['rag_answer_correctness'], 1)
        self.assertEqual(scores['rag_generation_judge_complete'], 1)
        self.faith.ainvoke.assert_awaited_once()
        self.correct.ainvoke.assert_awaited_once()

    async def test_missing_start_condition_is_faithful_but_not_correct(self):
        self.outputs['turns'][0]['answer'] = '等待期180日'
        self.faith.ainvoke.return_value['claims'] = self.faith.ainvoke.return_value['claims'][:1]
        self.correct.ainvoke.return_value['criteria'][1]['verdict'] = 'missing'
        scores, _ = await self.scores()
        self.assertEqual(scores['rag_faithfulness'], 1)
        self.assertEqual(scores['rag_required_fact_coverage'], 0.5)
        self.assertEqual(scores['rag_answer_correctness'], 0)

    async def test_wrong_retrieval_can_be_faithful_without_being_correct(self):
        self.outputs['turns'][0]['answer'] = '等待期90日'
        self.outputs['turns'][0]['tools'][0]['output'] = '其他产品等待期90日'
        self.faith.ainvoke.return_value = {'claims': [{'claim': '等待期90日', 'verdict': 'supported',
            'evidence_id': 'tool-1', 'quote': '等待期90日', 'reason': '与实际取错的材料一致'}]}
        self.correct.ainvoke.return_value['criteria'][0]['verdict'] = 'contradicted'
        self.correct.ainvoke.return_value['criteria'][0]['quote'] = '等待期90日'
        self.correct.ainvoke.return_value['criteria'][1]['verdict'] = 'missing'
        scores, _ = await self.scores()
        self.assertEqual(scores['rag_faithfulness'], 1)
        self.assertEqual(scores['rag_answer_correctness'], 0)

    async def test_forbidden_claim_forces_correctness_to_zero(self):
        self.outputs['turns'][0]['answer'] += '保证一定承保。'
        self.correct.ainvoke.return_value['violations'] = [{'quote': '保证一定承保', 'reason': '出现禁止承诺'}]
        scores, _ = await self.scores()
        self.assertEqual(scores['rag_required_fact_coverage'], 1)
        self.assertEqual(scores['rag_answer_correctness'], 0)

    async def test_unsupported_claim_lowers_faithfulness(self):
        self.faith.ainvoke.return_value['claims'][1].update(verdict='unsupported', evidence_id=None, quote=None)
        scores, _ = await self.scores()
        self.assertEqual(scores['rag_faithfulness'], 0.5)

    async def test_fake_citation_or_claim_is_an_error_not_a_quality_score(self):
        for change in [{'evidence_id': 'invented-source'}, {'quote': '实际材料没有这句话'},
                       {'claim': '回复中没有这句话'}]:
            with self.subTest(change=change):
                original = dict(self.faith.ainvoke.return_value['claims'][0])
                self.faith.ainvoke.return_value['claims'][0].update(change)
                scores, _ = await self.scores()
                self.assertNotIn('rag_faithfulness', scores)
                self.assertEqual(scores['rag_generation_judge_complete'], 0)
                self.assertEqual(scores['rag_answer_correctness'], 1)
                self.faith.ainvoke.return_value['claims'][0] = original

    async def test_duplicate_claims_cannot_inflate_score(self):
        self.faith.ainvoke.return_value['claims'].append(dict(self.faith.ainvoke.return_value['claims'][0]))
        scores, _ = await self.scores()
        self.assertNotIn('rag_faithfulness', scores)
        self.assertEqual(scores['rag_generation_judge_complete'], 0)

    async def test_missing_duplicate_or_unknown_fact_id_is_rejected(self):
        original = list(self.correct.ainvoke.return_value['criteria'])
        for items in [original[:1], original + original[:1],
                      [*original[:1], {**original[1], 'criterion_id': 'invented'}]]:
            self.correct.ainvoke.return_value['criteria'] = items
            scores, _ = await self.scores()
            self.assertNotIn('rag_answer_correctness', scores)
            self.assertNotIn('rag_required_fact_coverage', scores)
            self.assertEqual(scores['rag_generation_judge_complete'], 0)

    async def test_truncated_evidence_skips_faithfulness_but_can_check_correctness(self):
        self.outputs['turns'][0]['tools'][0]['output_truncated'] = True
        scores, _ = await self.scores()
        self.faith.ainvoke.assert_not_called()
        self.assertEqual(scores['rag_grounding_evidence_complete'], 0)
        self.assertNotIn('rag_faithfulness', scores)
        self.assertEqual(scores['rag_answer_correctness'], 1)
        self.assertEqual(scores['rag_generation_judge_complete'], 0)

    async def test_full_parent_artifact_is_used_instead_of_truncated_tool_text(self):
        tool = self.outputs['turns'][0]['tools'][0]
        tool.update(output_truncated=True, output='截断的正文', retrieval_trace={
            'parents': [{'text': self.answer, 'product_id': 2, 'section_path': ['2.3.1 等待期']}]})
        for claim in self.faith.ainvoke.return_value['claims']:
            claim['evidence_id'] = 'tool-1-parent-1'
        scores, _ = await self.scores()
        self.assertEqual(scores['rag_grounding_evidence_complete'], 1)
        self.assertEqual(scores['rag_faithfulness'], 1)

    async def test_no_claims_is_not_a_perfect_faithfulness_score(self):
        self.faith.ainvoke.return_value = {'claims': []}
        scores, _ = await self.scores()
        self.assertEqual(scores['rag_faithfulness_available'], 0)
        self.assertNotIn('rag_faithfulness', scores)

    async def test_judge_error_is_not_zero_quality_or_secret_leakage(self):
        self.faith.ainvoke.side_effect = TimeoutError('pretend-private-key')
        scores, result = await self.scores()
        self.assertNotIn('rag_faithfulness', scores)
        self.assertEqual(scores['rag_generation_judge_complete'], 0)
        self.assertNotIn('pretend-private-key', json.dumps(result))

    async def test_judge_deadline_is_bounded_without_retrying(self):
        import asyncio
        async def blocked(*args):
            await asyncio.Event().wait()
        self.faith.ainvoke.side_effect = blocked
        self.evaluator.timeout_seconds = 0.01
        scores, _ = await self.scores()
        self.assertNotIn('rag_faithfulness', scores)
        self.assertEqual(scores['rag_generation_judge_complete'], 0)
        self.faith.ainvoke.assert_awaited_once()

    async def test_judge_usage_is_recorded_separately_from_agent_usage(self):
        for judge, input_tokens, output_tokens in [(self.faith, 100, 10), (self.correct, 150, 20)]:
            parsed = judge.ainvoke.return_value
            judge.ainvoke.return_value = {'parsed': parsed, 'parsing_error': None,
                'raw': SimpleNamespace(usage_metadata={'input_tokens': input_tokens, 'output_tokens': output_tokens})}
        _, result = await self.scores()
        complete = next(r for r in result['results'] if r['key'] == 'rag_generation_judge_complete')
        usage = json.loads(complete['comment'])['judge_usage']
        self.assertEqual(usage, {'calls': 2, 'calls_with_usage': 2, 'calls_without_usage': 0,
                                 'input_tokens': 250, 'output_tokens': 30})
        self.assertNotIn('usage', self.outputs)

    async def test_unparseable_judge_output_has_no_quality_score(self):
        self.faith.ainvoke.return_value = {'parsed': None, 'raw': None, 'parsing_error': ValueError('invalid')}
        scores, _ = await self.scores()
        self.assertNotIn('rag_faithfulness', scores)
        self.assertEqual(scores['rag_generation_judge_complete'], 0)

    async def test_correctness_cannot_cite_text_absent_from_answer(self):
        self.correct.ainvoke.return_value['criteria'][0]['quote'] = '回复从未提及的文字'
        scores, _ = await self.scores()
        self.assertNotIn('rag_answer_correctness', scores)
        self.assertEqual(scores['rag_generation_judge_complete'], 0)

    async def test_fake_violation_quote_is_rejected(self):
        self.correct.ainvoke.return_value['violations'] = [{'quote': '从未出现的违规', 'reason': '评委臆测'}]
        scores, _ = await self.scores()
        self.assertNotIn('rag_answer_correctness', scores)

    async def test_oversized_context_is_skipped_without_truncation_or_spending(self):
        self.outputs['turns'][0]['tools'][0]['output'] = 'x' * 60001
        scores, _ = await self.scores()
        self.faith.ainvoke.assert_not_called()
        self.assertEqual(scores['rag_grounding_evidence_complete'], 0)
        self.assertEqual(scores['rag_answer_correctness'], 1)

    async def test_faithfulness_never_receives_gold_and_correctness_does_not_copy_retrieval(self):
        await self.scores()
        faith = json.loads(self.faith.ainvoke.call_args.args[0][1]['content'])
        correct = json.loads(self.correct.ainvoke.call_args.args[0][1]['content'])
        self.assertEqual(set(faith), {'question', 'answer', 'evidence'})
        self.assertNotIn('criteria', faith)
        self.assertNotIn('evidence', correct)
        self.assertEqual({x['criterion_id'] for x in correct['criteria']},
                         {u.unit_id for u in self.case.evidence_units})

    async def test_future_turn_tools_are_not_used(self):
        self.outputs['turns'][0]['tools'] = []
        self.outputs['turns'].append({'answer': '后续', 'done': True,
                                     'tools': [{'output': '后续才得到的证据'}]})
        self.faith.ainvoke.return_value['claims'] = []
        await self.scores()
        payload = json.loads(self.faith.ainvoke.call_args.args[0][1]['content'])
        self.assertEqual(payload['evidence'], [])

    async def test_non_applicable_and_failed_runs_make_no_model_requests(self):
        result = await self.evaluator.evaluate(self.inputs, self.outputs, {'case_id': 'context_budget'})
        self.assertEqual(result, {'results': []})
        self.outputs['turns'][0]['done'] = False
        scores, _ = await self.scores()
        self.assertEqual(scores, {'rag_generation_judge_complete': 0})
        self.faith.ainvoke.assert_not_called()
        self.correct.ainvoke.assert_not_called()

    async def test_sdk_accepts_async_evaluator_without_cloud_requests(self):
        from langsmith import tracing_context
        from langsmith.evaluation import run_evaluator
        from uuid import uuid4
        adapter = run_evaluator(self.evaluator.evaluate)
        run = SimpleNamespace(id=uuid4(), inputs=self.inputs, outputs=self.outputs)
        example = SimpleNamespace(inputs=self.inputs, outputs=self.reference, attachments={})
        with tracing_context(enabled=False):
            result = await adapter.aevaluate_run(run, example)
        self.assertEqual(len(result['results']), 6)


class GenerationConfigurationTests(unittest.TestCase):
    def test_judge_uses_explicit_model_and_bounded_requests(self):
        with patch('langchain_openai.ChatOpenAI') as model:
            evaluator = GenerationEvaluator.from_settings(load_retrieval_gold(), 'separate-judge', 45)
        self.assertEqual(evaluator.model_name, 'separate-judge')
        self.assertEqual(model.call_args.kwargs['model'], 'separate-judge')
        self.assertEqual(model.call_args.kwargs['temperature'], 0)
        self.assertEqual(model.call_args.kwargs['max_retries'], 0)
        self.assertEqual(model.call_args.kwargs['timeout'], 45)
        self.assertEqual(len(rubric_fingerprint()), 64)

    def test_cli_default_does_not_enable_paid_generation_evaluation(self):
        from scripts.evaluate_langsmith import arguments
        with patch.object(sys, 'argv', ['evaluate_langsmith.py', '--dataset-name', 'test']):
            args = arguments()
        self.assertFalse(args.generation_eval)
        self.assertIsNone(args.judge_model)


class GenerationPreflightTests(unittest.IsolatedAsyncioTestCase):
    async def test_check_only_does_not_initialize_judge_even_when_flag_is_present(self):
        import os
        from scripts import evaluate_langsmith as script
        with patch.object(sys, 'argv', ['evaluate_langsmith.py', '--dataset-name', 'test',
                                       '--generation-eval', '--relevance-eval', '--check-only']):
            args = script.arguments()
        client = Mock()
        client.read_dataset.return_value = SimpleNamespace(id='dataset', name='test', url='https://example.invalid')
        client.list_examples.return_value = [SimpleNamespace(id='example', inputs={'messages': ['问题']},
            outputs={'case_id': 'rag_waiting', 'category': 'rag', 'expected_points': '事实',
                     'forbidden_behaviors': '禁止编造'})]
        with patch.dict(os.environ, {'LANGSMITH_API_KEY': 'fake-offline-key'}), \
                patch.object(script, 'Client', return_value=client), \
                patch.object(script, 'wait_for_all_tracers'), \
                patch.object(script.GenerationEvaluator, 'from_settings') as create, \
                patch.object(script.RelevanceEvaluator, 'from_settings') as relevance_create:
            await script.main(args)
        create.assert_not_called()
        relevance_create.assert_not_called()
        client.close.assert_called_once()


if __name__ == '__main__':
    unittest.main(verbosity=2)
