import copy
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from app.evaluation.comparison import MATCHED_SETTINGS, compare_rerank_reports


class RerankComparisonTests(unittest.TestCase):
    def report(self, enabled):
        metadata = {key: 'fixed' for key in MATCHED_SETTINGS}
        metadata['rerank_enabled'] = enabled
        trace = {'product_id': 2, 'query': 'fixed query',
                 'rerank': {'status': 'applied' if enabled else 'disabled'},
                 'timing_ms': {'rerank': 1000 if enabled else 0},
                 'candidates': [{'child_id': 'child', 'parent_id': 'parent', 'product_id': 2,
                                 'clause_name': 'clause.pdf', 'parent_content_sha256': 'fixed'}]}
        output = {'cleanup_ok': True, 'usage': {'model_calls': 5 if enabled else 4,
                  'known_input_tokens': 100, 'known_output_tokens': 20, 'calls_without_usage': 0},
                  'total_ms': 10000, 'tools': [{}], 'turns': [{'tools': [{'retrieval_trace': trace}]}]}
        return {'metadata': metadata, 'experiment_name': 'on' if enabled else 'off', 'experiment_url': 'url',
                'cases': [{'case_id': 'rag_waiting', 'runtime_ok': True, 'outputs': output,
                           'retrieval_scores': [{'key': 'rag_trace_complete', 'score': 1}],
                           'generation_scores': [{'key': 'rag_answer_correctness', 'score': 0.5}],
                           'relevance_scores': []}]}

    def test_matching_experiments_are_compared_without_new_model_calls(self):
        result = compare_rerank_reports(self.report(False), self.report(True))
        self.assertEqual(result['delta_on_minus_off']['model_calls'], 1)
        self.assertEqual(result['identical_query_candidate_pairs'], 1)
        self.assertEqual(result['quality_metrics']['rag_answer_correctness']['delta_on_minus_off'], 0)

    def test_different_snapshot_prompt_model_or_code_is_rejected(self):
        for key in ['dataset_sha256', 'dataset_snapshot_at', 'generation_rubric_sha256',
                    'chat_model', 'workflow_sha256', 'integration_sha256']:
            on = self.report(True)
            on['metadata'][key] = 'changed'
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare_rerank_reports(self.report(False), on)

    def test_missing_configuration_or_reversed_modes_are_rejected(self):
        on = self.report(True)
        on['metadata'].pop('chat_model')
        with self.assertRaises(ValueError): compare_rerank_reports(self.report(False), on)
        with self.assertRaises(ValueError): compare_rerank_reports(self.report(True), self.report(False))

    def test_different_case_sets_or_repetition_counts_are_rejected(self):
        on = self.report(True)
        on['cases'].append(copy.deepcopy(on['cases'][0]))
        with self.assertRaises(ValueError): compare_rerank_reports(self.report(False), on)

    def test_missing_score_is_not_zero_or_a_comparable_delta(self):
        on = self.report(True)
        on['cases'][0]['generation_scores'] = []
        result = compare_rerank_reports(self.report(False), on)
        metric = result['quality_metrics']['rag_answer_correctness']
        self.assertIsNone(metric['on'])
        self.assertIsNone(metric['delta_on_minus_off'])
        self.assertFalse(metric['complete_pair'])

    def test_missing_in_both_groups_remains_visible_when_metric_was_enabled(self):
        off, on = self.report(False), self.report(True)
        off['metadata']['generation_eval_enabled'] = on['metadata']['generation_eval_enabled'] = True
        result = compare_rerank_reports(off, on)
        metric = result['quality_metrics']['rag_faithfulness']
        self.assertIsNone(metric['off'])
        self.assertIsNone(metric['on'])
        self.assertIsNone(metric['delta_on_minus_off'])

    def test_query_or_candidate_changes_are_not_called_identical_pairs(self):
        for field in ['query', 'candidates']:
            on = self.report(True)
            trace = on['cases'][0]['outputs']['turns'][0]['tools'][0]['retrieval_trace']
            trace[field] = 'different' if field == 'query' else [{'child_id': 'different'}]
            result = compare_rerank_reports(self.report(False), on)
            self.assertEqual(result['identical_query_candidate_pairs'], 0)

    def test_observed_knowledge_change_is_rejected(self):
        on = self.report(True)
        trace = on['cases'][0]['outputs']['turns'][0]['tools'][0]['retrieval_trace']
        trace['candidates'][0]['parent_content_sha256'] = 'changed'
        with self.assertRaises(ValueError): compare_rerank_reports(self.report(False), on)

    def test_scores_above_zero_do_not_imply_successful_execution(self):
        on = self.report(True)
        on['cases'][0]['runtime_ok'] = False
        result = compare_rerank_reports(self.report(False), on)
        self.assertEqual(result['on']['runtime_complete'], 0)

    def test_judge_tokens_are_separate_from_agent_tokens(self):
        import json
        off, on = self.report(False), self.report(True)
        for report in [off, on]:
            report['cases'][0]['generation_scores'].append({'key': 'rag_generation_judge_complete', 'score': 0,
                'comment': json.dumps({'judge_usage': {'calls': 2, 'calls_with_usage': 2,
                    'calls_without_usage': 0, 'input_tokens': 300, 'output_tokens': 50}})})
        result = compare_rerank_reports(off, on)
        self.assertEqual(result['off']['chat_tokens'], 120)
        self.assertEqual(result['off']['sdk_judge_usage']['known_tokens'], 350)


if __name__ == '__main__': unittest.main(verbosity=2)
