"""检索记录的纯函数；不初始化数据库、向量库或模型。"""

import hashlib
import html
import re
import unicodedata


def normalize_evidence(text: str) -> str:
    text = re.sub(r"<sup>.*?</sup>", "", text, flags=re.S)
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", html.unescape(text)))


def content_fingerprint(text: str) -> str:
    return "sha256:" + hashlib.sha256(normalize_evidence(text).encode()).hexdigest()


def child_record(document, rank, parent=None):
    metadata = document.metadata
    text = document.page_content
    product_id = metadata.get("product_id")
    return {
        "rank": rank,
        # 使用内容标识支持重复入库后的比较；存储主键单独保留，不作为金标准。
        "child_id": content_fingerprint(f"{product_id}\n{text}"),
        "storage_id": str(document.id or metadata.get("pk") or "") or None,
        "parent_id": str(metadata.get("parent_id", "")),
        "product_id": product_id,
        "clause_name": parent.clause_name if parent else metadata.get("clause_name"),
        "section_path": list(parent.section_path) if parent else [],
        "parent_content_sha256": content_fingerprint(parent.content) if parent else None,
        "source_version": metadata.get("source_version"),
        "text": text,
    }


def parent_record(parent, rank):
    return {
        "rank": rank, "parent_id": str(parent.id), "product_id": parent.product_id,
        "clause_name": parent.clause_name, "section_path": list(parent.section_path),
        "parent_content_sha256": content_fingerprint(parent.content),
        "source_version": None, "text": parent.content,
    }
