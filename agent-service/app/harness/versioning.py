"""可复现运行标识；只采集明确列出的非凭据配置。"""

import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

HARNESS_VERSION = "3.0.0"
RUNTIME_FILES = (
    "app/agents/orchestrator.py", "app/agents/schemas.py", "app/agents/supervisor.py",
    "app/agents/insurance_advisor.py", "app/agents/chitchat.py", "app/agents/context.py", "app/agents/tools.py",
    "app/harness/budget.py", "app/harness/contracts.py", "app/harness/evidence.py", "app/harness/facts.py",
    "app/harness/validation.py", "app/harness/telemetry.py", "app/harness/versioning.py",
    "app/core/config.py", "app/infra/llm.py", "app/infra/reranker.py", "app/infra/embeddings.py",
    "app/infra/retrieval_trace.py", "app/rag/retriever.py", "app/modules/chat/service.py",
)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def runtime_manifest(root: Path, settings):
    sources = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in RUNTIME_FILES}
    for name in ("pyproject.toml", "uv.lock"):
        sources[name] = hashlib.sha256((root / name).read_bytes()).hexdigest() if (root / name).exists() else "absent"
    dependencies = {name: version(name) for name in (
        "langgraph", "langchain", "langchain-core", "langchain-openai", "langgraph-checkpoint-postgres", "pydantic")}
    dependencies["python"] = ".".join(str(v) for v in sys.version_info[:3])
    config = {
        "chat_model": settings.llm.chat_model, "embedding_model": settings.rag.embedding_model,
        "embedding_dimensions": settings.rag.embedding_dimensions,
        "milvus_collection": settings.rag.milvus_collection, "rerank_enabled": settings.rag.rerank_enabled,
        "summary": settings.context.model_dump(), "budget": settings.harness.model_dump(),
        "max_delegations": settings.supervisor.max_delegations,
    }
    return {"version": HARNESS_VERSION, "runtime_id": fingerprint({"sources": sources, "config": config, "dependencies": dependencies}),
            "code_sha256": fingerprint(sources), "config_sha256": fingerprint(config), "config": config,
            "dependencies": dependencies}
