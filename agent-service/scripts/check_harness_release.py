"""只读取已有报告，适用于本地/CI；不初始化模型、数据库或LangSmith。"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.evaluation.release_gate import ReleasePolicy, compare_releases


def main(argv=None):
    parser = argparse.ArgumentParser(description="Harness版本对照与回归准入")
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--policy", type=Path, default=Path(__file__).resolve().parents[1] / "config/harness-release-policy.json")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    # 防止误覆盖唯一的基线/候选报告或策略。
    if args.output.resolve() in {p.resolve() for p in (args.baseline, args.candidate, args.policy)}:
        parser.error("输出路径不能覆盖输入报告或策略")
    try:
        policy = ReleasePolicy.model_validate_json(args.policy.read_text(encoding="utf-8"))
        result = compare_releases(json.loads(args.baseline.read_text(encoding="utf-8")),
                                  json.loads(args.candidate.read_text(encoding="utf-8")), policy)
        code = 0 if result["passed"] else 1
    except (ValueError, KeyError, TypeError, OSError) as exc:
        result = {"passed": False, "error_type": type(exc).__name__,
                  "errors": ["输入报告无效或不完整，请检查报告字段和策略"]}
        code = 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("准入通过" if code == 0 else "准入未通过")
    for error in result.get("errors", []):
        print("- " + error)
    print("报告：" + str(args.output))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
