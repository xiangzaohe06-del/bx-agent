import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from app.evaluation.retrieval import (
    RetrievalEvaluator, gold_fingerprint, load_retrieval_gold, ranked_metrics,
)


class RetrievalMetricTests(unittest.TestCase):
    def setUp(self):
        self.gold = load_retrieval_gold()
        self.case = next(case for case in self.gold.cases if case.case_id == 'rag_grace')
        self.evaluator = RetrievalEvaluator(self.gold)

    def document(self, unit=None):
        units = self.case.evidence_units if unit is None else [self.case.evidence_units[unit]]
        return {'product_id': self.case.product_id, 'clause_name': self.case.clause_name,
                'section_path': ['4 保险费交纳', '4.2 宽限期'],
                'parent_content_sha256': self.case.verified_parent_fingerprints[0],
                'source_version': None,
                'text': ' '.join(group[0] for u in units for group in u.term_groups)}

    def output(self, traces):
        return {'turns': [{'tools': [{'name': 'retrieve_insurance_clause', 'error': False,
                                     'retrieval_trace': trace} for trace in traces]}]}

    def trace(self, candidates=None, reranked=None, parents=None):
        return {'schema_version': 1, 'product_id': self.case.product_id,
                'candidates': candidates if candidates is not None else [self.document()],
                'reranked': reranked if reranked is not None else [self.document()],
                'parents': parents if parents is not None else [self.document()]}

    def scores(self, outputs):
        return {item['key']: item['score'] for item in self.evaluator.evaluate(
            {}, outputs, {'case_id': self.case.case_id})['results']}

    def test_gold_contains_exactly_two_existing_cases_and_six_units(self):
        self.assertEqual({case.case_id for case in self.gold.cases}, {'rag_grace', 'rag_waiting'})
        self.assertEqual(sum(len(case.evidence_units) for case in self.gold.cases), 6)

    def test_mrr_uses_actual_rank_and_k_cutoff(self):
        wrong = {**self.document(), 'text': '不相关正文'}
        result = ranked_metrics([wrong, wrong, self.document()], self.case, 5)
        self.assertEqual(result['hit'], 1)
        self.assertAlmostEqual(result['reciprocal_rank'], 1 / 3)
        self.assertEqual(result['evidence_coverage'], 1)
        self.assertEqual(ranked_metrics([wrong, wrong, self.document()], self.case, 2)['hit'], 0)

    def test_wrong_product_document_section_or_version_never_hits(self):
        for changes in [{'product_id': 3}, {'clause_name': '其他产品.pdf'},
                        {'section_path': ['4.20 其他章节']},
                        {'parent_content_sha256': 'sha256:' + '0' * 64},
                        {'source_version': 'sha256:' + '0' * 64}]:
            with self.subTest(changes=changes):
                result = ranked_metrics([{**self.document(), **changes}], self.case, 5)
                self.assertEqual(result['hit'], 0)

    def test_duplicate_chunks_do_not_inflate_evidence_coverage(self):
        result = ranked_metrics([self.document(0)] * 5, self.case, 5)
        self.assertEqual(result['evidence_coverage'], 1 / 4)

    def test_child_text_cannot_borrow_missing_facts_from_parent_metadata(self):
        doc = self.document(0)
        self.assertEqual(ranked_metrics([doc], self.case, 5)['evidence_coverage'], 1 / 4)

    def test_reranking_and_parent_expansion_are_scored_separately(self):
        output = self.output([self.trace(reranked=[self.document(0)])])
        scores = self.scores(output)
        self.assertEqual(scores['rag_candidates_evidence_coverage_at_10'], 1)
        self.assertEqual(scores['rag_reranked_evidence_coverage_at_5'], 1 / 4)
        self.assertEqual(scores['rag_final_evidence_coverage'], 1)

    def test_empty_retrieval_is_a_real_zero_not_missing_measurement(self):
        scores = self.scores(self.output([self.trace([], [], [])]))
        self.assertEqual(scores['rag_trace_complete'], 1)
        self.assertEqual(scores['rag_candidates_hit_at_10'], 0)
        self.assertEqual(scores['rag_final_evidence_coverage'], 0)

    def test_old_reports_missing_artifacts_have_no_fabricated_rank_scores(self):
        for outputs in [{}, {'turns': [{'tools': []}]},
                        {'turns': [{'tools': [{'name': 'retrieve_insurance_clause', 'output': '60日'}]}]}]:
            self.assertEqual(self.scores(outputs), {'rag_trace_complete': 0})

    def test_failed_or_partially_recorded_calls_do_not_hide_missing_traces(self):
        output = self.output([self.trace()])
        output['turns'][0]['tools'].append({'name': 'retrieve_insurance_clause', 'error': True})
        self.assertEqual(self.scores(output), {'rag_trace_complete': 0})

    def test_multiple_queries_are_averaged_not_cherry_picked(self):
        output = self.output([self.trace(), self.trace([], [], [])])
        scores = self.scores(output)
        self.assertEqual(scores['rag_candidates_hit_at_10'], 0.5)
        self.assertEqual(scores['rag_candidates_mrr_at_10'], 0.5)
        self.assertEqual(scores['rag_final_evidence_coverage'], 1)

    def test_later_turn_cannot_supply_evidence_for_annotated_turn(self):
        output = self.output([self.trace()])
        output['turns'].insert(0, {'tools': []})
        self.assertEqual(self.scores(output), {'rag_trace_complete': 0})

    def test_non_rag_cases_receive_no_rag_scores(self):
        self.assertEqual(self.evaluator.evaluate({}, self.output([self.trace()]),
                                                {'case_id': 'followup_known'}), {'results': []})

    def test_langsmith_sdk_accepts_scores_and_non_applicable_cases(self):
        from langsmith import tracing_context
        from langsmith.evaluation import run_evaluator
        from types import SimpleNamespace
        from uuid import uuid4
        adapter = run_evaluator(self.evaluator.evaluate)
        run = SimpleNamespace(id=uuid4(), inputs={'messages': ['问题']},
                              outputs=self.output([self.trace()]))
        with tracing_context(enabled=False):
            result = adapter.evaluate_run(run, SimpleNamespace(inputs=run.inputs, attachments={}, outputs={'case_id': self.case.case_id}))
            self.assertEqual(len(result['results']), 8)
            result = adapter.evaluate_run(run, SimpleNamespace(inputs=run.inputs, attachments={}, outputs={'case_id': 'followup_known'}))
            self.assertEqual(result['results'], [])

    def test_changing_gold_changes_experiment_fingerprint(self):
        modified = self.gold.model_copy(deep=True)
        modified.cases[0].evidence_units[0].description += '新版本'
        self.assertNotEqual(gold_fingerprint(self.gold), gold_fingerprint(modified))


if __name__ == '__main__':
    unittest.main(verbosity=2)
