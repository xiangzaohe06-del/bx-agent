"""回答评估器共用的请求边界与用量记录，不初始化客户端。"""

import asyncio
import json
import re

from app.infra.retrieval_trace import normalize_evidence


def normalize_quote(text):
    return re.sub(r"[*`_]", "", normalize_evidence(text))


def create_judge_model(model_name, timeout_seconds):
    from langchain_openai import ChatOpenAI
    from app.core.config import settings
    return ChatOpenAI(
        model=model_name, api_key=settings.llm.dashscope_api_key,
        base_url=settings.llm.dashscope_base_url, temperature=0,
        max_tokens=5000, timeout=timeout_seconds, max_retries=0,
        extra_body={"enable_thinking": False}, use_responses_api=False,
    )


async def invoke_judge(judge, prompt, payload, usage, timeout_seconds):
    usage["calls"] += 1
    result = await asyncio.wait_for(judge.ainvoke([
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]), timeout_seconds)
    if isinstance(result, dict) and "parsed" in result:
        raw = result.get("raw")
        tokens = getattr(raw, "usage_metadata", None)
        if tokens and all(isinstance(tokens.get(k), int) for k in ["input_tokens", "output_tokens"]):
            usage["calls_with_usage"] += 1
            usage["input_tokens"] += tokens["input_tokens"]
            usage["output_tokens"] += tokens["output_tokens"]
        if result.get("parsing_error") or result.get("parsed") is None:
            raise ValueError("评委未返回完整的结构化判断")
        return result["parsed"]
    return result
