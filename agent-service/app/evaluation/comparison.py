"""比较重排开关实验；不调用模型，缺失评分不当作0，不宣称小样本因果结论。"""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

MATCHED_SETTINGS = [
    "dataset_sha256", "dataset_snapshot_at", "workflow_sha256", "integration_sha256",
    "chat_model", "embedding_model", "embedding_dimensions", "milvus_collection", "max_delegations",
    "retrieval_gold_version", "retrieval_gold_sha256", "generation_eval_enabled", "relevance_eval_enabled",
    "generation_rubric_sha256", "generation_judge_model", "generation_judge_timeout",
    "generation_judge_temperature", "generation_judge_max_tokens", "generation_judge_max_retries",
    "relevance_rubric_sha256", "relevance_judge_model", "relevance_judge_timeout",
    "relevance_judge_temperature", "relevance_judge_max_tokens", "relevance_judge_max_retries",
]


def _traces(row):
    return [tool['retrieval_trace'] for turn in row['outputs'].get('turns', [])
            for tool in turn.get('tools', []) if isinstance(tool.get('retrieval_trace'), dict)]


def _candidate_signatures(rows):
    signatures = Counter()
    for row in rows:
        for trace in _traces(row):
            signatures[(row['case_id'], trace.get('product_id'), trace.get('query'),
                        tuple(item.get('child_id') for item in trace.get('candidates', [])))] += 1
    return signatures


def _observed_versions(rows):
    versions = {}
    for row in rows:
        for trace in _traces(row):
            for doc in trace.get('candidates', []):
                if doc.get('parent_id') and doc.get('parent_content_sha256'):
                    key = (doc.get('product_id'), doc.get('clause_name'), doc['parent_id'])
                    value = doc['parent_content_sha256']
                    if key in versions and versions[key] != value:
                        raise ValueError('同一实验中观察到章节正文改变')
                    versions[key] = value
    return versions


def _metrics(rows):
    values = {}
    for row in rows:
        seen = set()
        for field in ['retrieval_scores', 'generation_scores', 'relevance_scores']:
            for item in row.get(field, []):
                key, score = item['key'], item.get('score')
                if key in seen:
                    raise ValueError('单题出现重复评分键')
                seen.add(key)
                if isinstance(score, (int, float)) and math.isfinite(score):
                    values.setdefault(key, []).append(score)
    return {key: {'mean': mean(scores), 'received': len(scores), 'total_cases': len(rows)}
            for key, scores in sorted(values.items())}


def _summary(rows):
    judge_usage = {'calls': 0, 'calls_with_usage': 0, 'calls_without_usage': 0,
                   'input_tokens': 0, 'output_tokens': 0, 'recorded_summaries': 0}
    for row in rows:
        for field in ['generation_scores', 'relevance_scores']:
            for score in row.get(field, []):
                if score['key'] in {'rag_generation_judge_complete', 'rag_relevance_judge_complete'}:
                    detail = json.loads(score.get('comment') or '{}')
                    usage = detail.get('judge_usage')
                    if isinstance(usage, dict):
                        judge_usage['recorded_summaries'] += 1
                        for key in ['calls', 'calls_with_usage', 'calls_without_usage', 'input_tokens', 'output_tokens']:
                            judge_usage[key] += usage.get(key, 0)
    judge_usage['known_tokens'] = judge_usage['input_tokens'] + judge_usage['output_tokens']
    return {
        'cases': len(rows), 'runtime_complete': sum(bool(row.get('runtime_ok')) for row in rows),
        'cleanup_complete': sum(bool(row['outputs'].get('cleanup_ok')) for row in rows),
        'model_calls': sum(row['outputs']['usage']['model_calls'] for row in rows),
        'chat_tokens': sum(row['outputs']['usage']['known_input_tokens'] + row['outputs']['usage']['known_output_tokens'] for row in rows),
        'calls_without_usage': sum(row['outputs']['usage']['calls_without_usage'] for row in rows),
        'tool_calls': sum(len(row['outputs'].get('tools', [])) for row in rows),
        'case_seconds': sum(row['outputs']['total_ms'] for row in rows) / 1000,
        'rerank_status_counts': dict(Counter(trace.get('rerank', {}).get('status', 'unknown')
                                            for row in rows for trace in _traces(row))),
        'rerank_seconds': sum(trace.get('timing_ms', {}).get('rerank', 0) for row in rows for trace in _traces(row)) / 1000,
        'sdk_judge_usage': judge_usage,
        'metrics': _metrics(rows),
    }


def compare_rerank_reports(off, on):
    if off.get('metadata', {}).get('rerank_enabled') is not False or on.get('metadata', {}).get('rerank_enabled') is not True:
        raise ValueError('必须先传关闭重排报告，再传开启重排报告')
    for key in MATCHED_SETTINGS:
        if key not in off['metadata'] or key not in on['metadata'] or off['metadata'][key] != on['metadata'][key]:
            raise ValueError(f'实验配置不一致或缺失：{key}')
    before, after = off['cases'], on['cases']
    if not before or Counter(row['case_id'] for row in before) != Counter(row['case_id'] for row in after):
        raise ValueError('两组题目及重复次数必须一致且非空')
    off_versions, on_versions = _observed_versions(before), _observed_versions(after)
    if any(off_versions[key] != on_versions[key] for key in off_versions.keys() & on_versions.keys()):
        raise ValueError('两组共有章节的正文指纹不同，停止比较')
    a, b = _summary(before), _summary(after)
    keys = a['metrics'].keys() | b['metrics'].keys()
    if off['metadata']['generation_eval_enabled'] is True:
        keys |= {'rag_faithfulness', 'rag_answer_correctness', 'rag_required_fact_coverage'}
    if off['metadata']['relevance_eval_enabled'] is True:
        keys |= {'rag_candidates_context_precision_at_10', 'rag_reranked_context_precision_at_5',
                 'rag_final_context_precision', 'rag_answer_relevance'}
    metrics = {}
    for key in sorted(keys):
        left, right = a['metrics'].get(key), b['metrics'].get(key)
        comparable = bool(left and right and left['received'] == len(before) and right['received'] == len(after))
        metrics[key] = {'off': left, 'on': right, 'complete_pair': comparable,
                        'delta_on_minus_off': right['mean'] - left['mean'] if comparable else None}
    signatures_off, signatures_on = _candidate_signatures(before), _candidate_signatures(after)
    return {
        'comparison_rules_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'off_experiment': off['experiment_name'], 'on_experiment': on['experiment_name'],
        'off_url': off['experiment_url'], 'on_url': on['experiment_url'],
        'matched_settings': {key: off['metadata'][key] for key in MATCHED_SETTINGS},
        'off': a, 'on': b, 'quality_metrics': metrics,
        'delta_on_minus_off': {key: b[key] - a[key] for key in ['model_calls', 'chat_tokens', 'tool_calls', 'case_seconds']},
        'identical_query_candidate_pairs': sum((signatures_off & signatures_on).values()),
        'off_retrieval_calls': sum(signatures_off.values()), 'on_retrieval_calls': sum(signatures_on.values()),
        'limits': ['完整Agent两组运行，不是冻结候选后只改变排序的因果实验；查询改写和工具次数可能不同。',
                   '同题一次结果不能证明稳定优劣；共同章节指纹一致也不代表核验了整个索引。',
                   '质量指标缺失时不计算差值；必须同时查看完整性、可用性及received数量。',
                   '聊天token不含评委和向量化全部费用；耗时包含清理，评委用量见各题评分详情。'],
    }
