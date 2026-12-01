"""比较同一题库快照的重排off/on报告；只做本地汇总，不调用模型。"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.evaluation.comparison import compare_rerank_reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--off', required=True, type=Path)
    parser.add_argument('--on', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    comparison = compare_rerank_reports(json.loads(args.off.read_text(encoding='utf-8')),
                                        json.loads(args.on.read_text(encoding='utf-8')))
    output = args.output or args.off.parent / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-rerank-comparison.json')
    output.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding='utf-8')
    for mode in ['off', 'on']:
        row = comparison[mode]
        print(f"{mode}: {row['runtime_complete']}/{row['cases']}题完成，{row['model_calls']}次模型调用，"
              f"{row['chat_tokens']}个已知聊天token，累计{row['case_seconds']:.2f}秒")
    print('查询与原始候选完全相同的调用配对数：', comparison['identical_query_candidate_pairs'])
    print('对照报告：', output)


if __name__ == '__main__':
    main()
