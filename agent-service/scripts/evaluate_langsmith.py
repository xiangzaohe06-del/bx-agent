"""网页题库驱动本机Agent；代码检索评分、可选回答评委与Dataset关联评分分别记录。"""

import argparse
import asyncio
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# 支持从后端目录直接执行python scripts/evaluate_langsmith.py。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import APP_ROOT
from langsmith import Client, aevaluate
from langchain_core.tracers.langchain import wait_for_all_tracers
from app.core.logging import configure_logging
from app.evaluation.remote_dataset import (
    RemoteReference, RemoteEvaluationTarget, evaluate_operational,
    remote_fingerprint, validate_remote_examples,
)
from app.evaluation.runner import EvaluationTarget, evaluation_agent, evaluation_metadata
from app.evaluation.retrieval import load_retrieval_gold, gold_fingerprint, RetrievalEvaluator
from app.evaluation.generation import GenerationEvaluator, GENERATION_KEYS, RUBRIC_VERSION, rubric_fingerprint
from app.evaluation.relevance import (
    RelevanceEvaluator, RELEVANCE_KEYS, RUBRIC_VERSION as RELEVANCE_VERSION,
    rubric_fingerprint as relevance_fingerprint,
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-name", required=True, help="网页Dataset的完整名称")
    parser.add_argument("--check-only", action="store_true", help="仅远端读取与校验，不调用模型、不创建实验")
    parser.add_argument("--case", action="append", dest="case_ids", help="只运行指定case_id，可重复传入")
    parser.add_argument("--limit", type=int, help="按case_id排序后最多运行多少题")
    parser.add_argument("--timeout", type=int, default=180, help="单题全部轮次的超时秒数")
    parser.add_argument("--repetitions", type=int, default=1, help="每题重复次数，默认1")
    parser.add_argument("--experiment-prefix", default="insurance-web-baseline")
    parser.add_argument("--generation-eval", action="store_true", help="开启两道条款题的依据与正确性模型评委，会增加费用")
    parser.add_argument("--relevance-eval", action="store_true", help="开启两道条款题的材料精确率与回答相关性评委，会增加费用")
    parser.add_argument("--rerank-mode", choices=["on", "off"], help="本次进程的重排模式，默认遵循RAG_RERANK_ENABLED")
    parser.add_argument("--dataset-as-of", help="读取固定UTC版本快照，如2026-11-29T00:00:00+00:00，用于同题对比")
    parser.add_argument("--judge-model", help="第二/三阶段评委模型，默认EVAL_JUDGE_MODEL或CHAT_MODEL，使用已配置的百炼兼容接口")
    parser.add_argument("--judge-timeout", type=int, default=60, help="单次评委请求超时秒数，默认60，不自动重试")
    return parser.parse_args()


async def main(args):
    if args.timeout <= 0 or args.repetitions <= 0 or (args.limit is not None and args.limit <= 0):
        raise ValueError("timeout、repetitions和limit必须为正整数")
    if args.judge_timeout <= 0 or (args.judge_model and not (args.generation_eval or args.relevance_eval)):
        raise ValueError("judge-timeout必须为正数；judge-model必须与generation-eval或relevance-eval一起使用")
    if not os.environ.get("LANGSMITH_API_KEY"):
        raise ValueError("后端.env缺少LANGSMITH_API_KEY")
    configure_logging("INFO")
    client = Client(timeout_ms=15000)
    try:
        dataset = await asyncio.to_thread(client.read_dataset, dataset_name=args.dataset_name)
        snapshot_time = (datetime.fromisoformat(args.dataset_as_of.replace("Z", "+00:00"))
                         if args.dataset_as_of else datetime.now(timezone.utc))
        if snapshot_time.utcoffset() is None:
            raise ValueError("dataset-as-of必须包含时区")
        snapshot_time = snapshot_time.astimezone(timezone.utc)
        # 一次性读取版本快照；本入口从不创建、同步或覆盖远端题库。
        examples = await asyncio.to_thread(
            lambda: list(client.list_examples(dataset_id=dataset.id, as_of=snapshot_time)))
        validate_remote_examples(examples)
        retrieval_gold = load_retrieval_gold()
        examples.sort(key=lambda example: example.outputs["case_id"])
        if args.case_ids:
            unknown = set(args.case_ids) - {item.outputs["case_id"] for item in examples}
            if unknown:
                raise ValueError(f"题库不存在case_id：{', '.join(sorted(unknown))}")
            examples = [item for item in examples if item.outputs["case_id"] in args.case_ids]
        if args.limit is not None:
            examples = examples[:args.limit]
        print(f"题库：{dataset.name}，本次选择{len(examples)}题，每题{args.repetitions}次")
        print(f"题库页面：{dataset.url}")
        for example in examples:
            reference = RemoteReference.model_validate(example.outputs)
            print(f"  {reference.case_id} [{reference.category}]")
        gold_ids = {case.case_id for case in retrieval_gold.cases}
        print(f"本次匹配检索金标准{sum(item.outputs['case_id'] in gold_ids for item in examples)}题；阶段指标由代码计算，不调用评委模型。")
        from app.core.config import settings
        judge_model = args.judge_model or os.getenv("EVAL_JUDGE_MODEL") or settings.llm.chat_model
        rerank_enabled = settings.rag.rerank_enabled if args.rerank_mode is None else args.rerank_mode == "on"
        print(f"本次重排：{'开启' if rerank_enabled else '关闭，保留原始召回顺序'}；题库快照：{snapshot_time.isoformat()}")
        print(f"第二阶段模型评分：{'开启，评委模型为' + judge_model if args.generation_eval else '关闭；加--generation-eval显式开启'}")
        print(f"第三阶段模型评分：{'开启，评委模型为' + judge_model if args.relevance_eval else '关闭；加--relevance-eval显式开启'}")
        if args.check_only:
            print("远端题库校验通过；未初始化Agent、未调用模型、未创建实验。")
            return

        # 在生成版本指纹前应用本次实验覆盖，确保报告与实际Graph使用同一配置。
        settings.rag.rerank_enabled = rerank_enabled
        metadata = evaluation_metadata(remote_fingerprint(examples))
        metadata["rerank_enabled"] = rerank_enabled
        metadata.update({"retrieval_gold_version": retrieval_gold.version,
                         "retrieval_gold_sha256": gold_fingerprint(retrieval_gold)})
        metadata.update({"generation_eval_enabled": args.generation_eval,
                         "generation_rubric_version": RUBRIC_VERSION,
                         "generation_rubric_sha256": rubric_fingerprint(),
                         "generation_judge_model": judge_model if args.generation_eval else None,
                         "generation_judge_temperature": 0, "generation_judge_timeout": args.judge_timeout,
                         "generation_judge_max_retries": 0, "generation_judge_max_tokens": 5000})
        metadata.update({"relevance_eval_enabled": args.relevance_eval,
                         "relevance_rubric_version": RELEVANCE_VERSION,
                         "relevance_rubric_sha256": relevance_fingerprint(),
                         "relevance_judge_model": judge_model if args.relevance_eval else None,
                         "relevance_judge_temperature": 0, "relevance_judge_timeout": args.judge_timeout,
                         "relevance_judge_max_retries": 0, "relevance_judge_max_tokens": 5000})
        metadata.update({"evaluation_type": "web_dataset", "dataset_snapshot_at": snapshot_time.isoformat(),
                         "semantic_scoring": "+".join(["dataset_bound_server_evaluators"]
                             + (["sdk_generation_evaluators"] if args.generation_eval else [])
                             + (["sdk_relevance_evaluators"] if args.relevance_eval else [])),
                         "integration_sha256": hashlib.sha256(
                             (APP_ROOT / "app/evaluation/remote_dataset.py").read_bytes()
                             + Path(__file__).read_bytes()
                             + (APP_ROOT / "app/evaluation/runner.py").read_bytes()).hexdigest()})
        rows = []
        evaluators = [evaluate_operational, RetrievalEvaluator(retrieval_gold).evaluate]
        if args.generation_eval:
            evaluators.append(GenerationEvaluator.from_settings(
                retrieval_gold, judge_model, args.judge_timeout).evaluate)
        if args.relevance_eval:
            evaluators.append(RelevanceEvaluator.from_settings(
                retrieval_gold, judge_model, args.judge_timeout).evaluate)
        # 仅改变当前测评进程，不写.env或索引；真实服务默认设置不变。
        settings.rag.rerank_enabled = rerank_enabled
        async with evaluation_agent() as agent:
            target = RemoteEvaluationTarget(EvaluationTarget(agent, timeout_seconds=args.timeout))
            experiment = await aevaluate(
                target.run, data=examples,
                evaluators=evaluators, client=client,
                experiment_prefix=args.experiment_prefix, metadata=metadata,
                description="网页题库驱动本机Agent；检索代码评分、可选回答评委及Dataset关联评分分别记录",
                max_concurrency=1, num_repetitions=args.repetitions, blocking=False,
                disable_evaluator_tracing=True,
            )
            async for row in experiment:
                reference = row["example"].outputs
                scores = [{"key": score.key, "score": score.score, "comment": score.comment}
                          for score in row["evaluation_results"]["results"]]
                run = row.get("run")
                output = (run.outputs or {}) if run else {}
                # 不把“运行成功”标为“业务通过”；服务端语义分数可能稍后才到达。
                operational = [score for score in scores if score["key"] in {"execution_complete", "cleanup_complete"}]
                runtime_ok = (len(operational) == 2 and all(score["score"] == 1 for score in operational)
                              and not row.get("error"))
                rows.append({"case_id": reference["case_id"], "category": reference["category"],
                             "run_id": str(run.id) if run else None,
                             "runtime_ok": runtime_ok, "outputs": output, "operational_scores": operational,
                             "retrieval_scores": [score for score in scores if score["key"].startswith("rag_")
                                                  and score["key"] not in GENERATION_KEYS | RELEVANCE_KEYS],
                             "generation_scores": [score for score in scores if score["key"] in GENERATION_KEYS],
                             "relevance_scores": [score for score in scores if score["key"] in RELEVANCE_KEYS]})
                print(f"{'运行完成' if runtime_ok else '运行异常'}：{reference['case_id']}")
            await experiment.wait()

        report = {"experiment_name": experiment.experiment_name,
                  "experiment_url": await experiment.get_comparison_url(),
                  "dataset_name": dataset.name, "dataset_url": dataset.url, "metadata": metadata,
                  "runtime_ok": sum(row["runtime_ok"] for row in rows), "total": len(rows), "cases": rows,
                  "semantic_scores_status": "请在LangSmith实验页查看；本地未等待服务端业务评估器完成",
                  "generation_scores_status": ("SDK回答评委已启用；详见各题generation_scores及其完整性标记"
                                               if args.generation_eval else "未开启第二阶段回答评委"),
                  "relevance_scores_status": ("SDK相关性评委已启用；详见各题relevance_scores及其完整性标记"
                                              if args.relevance_eval else "未开启第三阶段相关性评委"),
                  "note": "运行完成率不是业务正确率；token仅包含已采集的聊天模型用量。"}
        directory = APP_ROOT / "data/evaluation/results"
        directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = directory / f"{timestamp}-web.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"运行完成：{report['runtime_ok']}/{report['total']}")
        print(f"实验页面：{report['experiment_url']}")
        print(f"本地报告：{path}")
        print(report["semantic_scores_status"])
        if report["runtime_ok"] != report["total"]:
            raise SystemExit(1)
    finally:
        await asyncio.to_thread(wait_for_all_tracers)
        await asyncio.to_thread(client.flush, timeout=15)
        client.close()


if __name__ == "__main__":
    options = arguments()
    asyncio.run(main(options), loop_factory=asyncio.SelectorEventLoop if sys.platform == "win32" else None)
