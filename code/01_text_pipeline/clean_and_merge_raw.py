#!/usr/bin/env python3
"""
clean_and_merge_raw.py
======================
Deterministic, auditable merging, deduplication, artifact-stripping, and PII
redaction pipeline for the team's 3 full raw social media corpus files:
  1. raw/member_1_zh.csv   (Priority 1: full-text Zhihu + Xiaohongshu, 815 rows)
  2. raw/member_1_zh_2.csv (Priority 2: Zhihu search-result cards + Xiaohongshu, 928 rows)
  3. raw/member_2_en_2.csv (Complete English Reddit export across 4 subreddits, 4,012 rows;
                            100% superset of earlier partial 1,711-row member_2_en.csv)

Outputs:
  - merged_zh_corpus.csv   (merged & deduplicated Chinese corpus)
  - merged_all_corpus.csv  (full bilingual deduplicated master corpus)
  - merge_audit.json       (complete PRISMA-style Stage 0 -> Stage 1 audit log)
"""

from __future__ import annotations

import csv
import html
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

BASE = Path(__file__).resolve().parent / "local_data"  # Place raw CSVs in local_data/raw/ (withheld from public archive)
RAW = BASE / "raw"

UNREAD_PREFIX_RE = re.compile(r"^\(\d+\s*封私信[^)]*\)\s*")
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]+")
READ_MORE_RE = re.compile(r"阅读全文[\s\u200b]*$")
HTML_TAG_RE = re.compile(r"<[^>]+>")
SEARCH_CARD_AUTHOR_RE = re.compile(r"^([^：:\n]{1,40})[：:]\s*(.*)$", re.DOTALL)

# PII patterns
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CN_PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
REDDIT_USER_RE = re.compile(r"(?<![A-Za-z0-9_])/?u/[A-Za-z0-9_-]{3,25}\b")
AT_HANDLE_RE = re.compile(r"(?<![A-Za-z0-9_.])@[A-Za-z0-9_\u4e00-\u9fff-]{2,25}")
WECHAT_ID_RE = re.compile(r"(?:微信号?|微信|vx|VX|V信|qq号?|QQ)[：:\s]*([A-Za-z0-9_-]{5,24})")

BOT_PATTERNS = [
    "i am a bot",
    "this action was performed automatically",
    "your submission has been removed due to your account",
]


def canon_url(u: str) -> str:
    u = (u or "").strip().split("#")[0]
    if any(dom in u for dom in ("xiaohongshu.com/", "zhihu.com/question/", "zhuanlan.zhihu.com/", "reddit.com/")):
        u = u.split("?")[0].rstrip("/")
    return u


def redact_pii(text: str) -> Tuple[str, int]:
    count = 0
    for pat, repl in [
        (EMAIL_RE, "[REDACTED_EMAIL]"),
        (CN_PHONE_RE, "[REDACTED_PHONE]"),
        (REDDIT_USER_RE, "[REDACTED_USER]"),
        (AT_HANDLE_RE, "[REDACTED_HANDLE]"),
    ]:
        text, n = pat.subn(repl, text)
        count += n

    def _mask_wx(m: re.Match) -> str:
        nonlocal count
        count += 1
        full = m.group(0)
        val = m.group(1)
        return full.replace(val, "[REDACTED_CONTACT]")

    text = WECHAT_ID_RE.sub(_mask_wx, text)
    return text, count


def clean_title(title: str) -> str:
    t = html.unescape(title or "")
    t = ZERO_WIDTH_RE.sub("", t).strip()
    t = UNREAD_PREFIX_RE.sub("", t).strip()
    return re.sub(r"\s+", " ", t)


def clean_text_body(text: str, is_search_card: bool, lang: str) -> Tuple[str, bool, int]:
    t = html.unescape(text or "")
    t = ZERO_WIDTH_RE.sub("", t).strip()
    t = READ_MORE_RE.sub("", t).strip()
    stripped_author = False
    if is_search_card and lang == "zh":
        m = SEARCH_CARD_AUTHOR_RE.match(t)
        if m:
            prefix = m.group(1).strip()
            # Guard against legitimate non-handle prefixes just in case
            if prefix not in {"原因", "看法", "总结", "建议", "注意", "提醒", "问", "答"}:
                t = m.group(2).strip()
                stripped_author = True
    # Strip any residual HTML tags
    t = HTML_TAG_RE.sub(" ", t)
    t, pii_hits = redact_pii(t)
    t = re.sub(r"\s+", " ", t).strip()
    return t, stripped_author, pii_hits


def norm_for_dedup(text: str, lang: str) -> str:
    if lang == "zh":
        return re.sub(r"[\s，。！？、；：“”‘’\"'（）()【】\[\].,!?;:\-—…]+", "", text).lower()
    return re.sub(r"\s+", " ", text.strip().lower())


def load_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    zh1 = load_csv(RAW / "member_1_zh.csv")
    zh2 = load_csv(RAW / "member_1_zh_2.csv")
    en = load_csv(RAW / "member_2_en_2.csv")

    audit = {
        "stage0_raw_counts": {
            "member_1_zh": len(zh1),
            "member_1_zh_2": len(zh2),
            "raw_zh_total": len(zh1) + len(zh2),
            "member_2_en_full": len(en),
            "raw_all_total": len(zh1) + len(zh2) + len(en),
        },
        "drops": Counter(),
        "pii_redactions": {
            "search_card_author_prefixes_stripped": 0,
            "inline_pii_tokens_redacted": 0,
        },
        "dropped_records_sample": [],
    }

    zh_merged: List[Dict[str, object]] = []
    seen_zh_urls = set()
    seen_zh_norm_texts = set()
    zh1_norm_corpus: List[str] = []

    def process_zh_file(rows: List[Dict[str, str]], source_tag: str) -> None:
        for r in rows:
            raw_text = (r.get("text_excerpt") or "").strip()
            raw_title = (r.get("title_or_context") or "").strip()
            raw_url = (r.get("source_url") or "").strip()
            plat = (r.get("platform") or "").strip()
            qc = (r.get("query_cluster") or "").strip()
            yr = (r.get("post_year") or "").strip()

            is_search_card = (
                source_tag == "member_1_zh_2"
                and plat == "Zhihu"
                and ("搜索结果" in raw_title or "zhihu.com/search?" in raw_url or "阅读全文" in raw_text)
            )

            text_clean, stripped_auth, pii_hits = clean_text_body(raw_text, is_search_card, "zh")
            if stripped_auth:
                audit["pii_redactions"]["search_card_author_prefixes_stripped"] += 1
            audit["pii_redactions"]["inline_pii_tokens_redacted"] += pii_hits

            # Drop non-text / image-only rows
            if len(text_clean) < 5 or not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", text_clean):
                audit["drops"]["zh_non_text_or_image_only"] += 1
                audit["dropped_records_sample"].append(
                    {"source": source_tag, "orig_id": r["doc_id"], "reason": "non_text_or_image_only"}
                )
                continue

            curl = canon_url(raw_url)
            is_search_url = "zhihu.com/search?" in raw_url
            if not is_search_url and curl in seen_zh_urls:
                audit["drops"]["zh_duplicate_canonical_url"] += 1
                continue

            ntext = norm_for_dedup(text_clean, "zh")
            if ntext in seen_zh_norm_texts:
                audit["drops"]["zh_duplicate_exact_text"] += 1
                continue

            # Cross-file substring match: if zh2 snippet is contained in an already-kept zh1 full answer
            if source_tag == "member_1_zh_2" and len(ntext) >= 30:
                probe = ntext[:35]
                if any(probe in z1t for z1t in zh1_norm_corpus):
                    audit["drops"]["zh2_substring_of_zh1_fulltext"] += 1
                    continue

            if not is_search_url:
                seen_zh_urls.add(curl)
            seen_zh_norm_texts.add(ntext)
            if source_tag == "member_1_zh":
                zh1_norm_corpus.append(ntext)

            title_c = clean_title(raw_title)
            year_verified = not is_search_card

            zh_merged.append({
                "source_file": source_tag,
                "orig_doc_id": r["doc_id"],
                "language": "zh",
                "platform": plat,
                "query_cluster": qc,
                "post_year": yr,
                "year_verified": "true" if year_verified else "false",
                "is_search_card": "true" if is_search_card else "false",
                "source_url": curl,
                "title_clean": title_c,
                "text_clean": text_clean,
                "char_len": len(text_clean),
            })

    # Priority 1: member_1_zh.csv (full text, real dates); Priority 2: member_1_zh_2.csv
    process_zh_file(zh1, "member_1_zh")
    process_zh_file(zh2, "member_1_zh_2")

    # Assign sequential IDs to merged ZH corpus
    for idx, rec in enumerate(zh_merged, start=1):
        rec["merged_doc_id"] = f"ZH_{idx:04d}"

    # Process EN file
    en_merged: List[Dict[str, object]] = []
    seen_en_urls = set()
    seen_en_norm_texts = set()

    for r in en:
        raw_text = (r.get("text_excerpt") or "").strip()
        raw_title = (r.get("title_or_context") or "").strip()
        raw_url = (r.get("source_url") or "").strip()
        plat = (r.get("platform") or "").strip()
        qc = (r.get("query_cluster") or "").strip()
        yr = (r.get("post_year") or "").strip()

        low = raw_text.lower()
        if any(bp in low for bp in BOT_PATTERNS):
            audit["drops"]["en_bot_or_automod"] += 1
            audit["dropped_records_sample"].append(
                {"source": "member_2_en", "orig_id": r["doc_id"], "reason": "bot_or_automod"}
            )
            continue

        text_clean, _, pii_hits = clean_text_body(raw_text, False, "en")
        audit["pii_redactions"]["inline_pii_tokens_redacted"] += pii_hits

        if len(text_clean) < 10:
            audit["drops"]["en_too_short"] += 1
            continue

        curl = canon_url(raw_url)
        if curl in seen_en_urls:
            audit["drops"]["en_duplicate_canonical_url"] += 1
            continue

        ntext = norm_for_dedup(text_clean, "en")
        if ntext in seen_en_norm_texts:
            audit["drops"]["en_duplicate_exact_text"] += 1
            continue

        seen_en_urls.add(curl)
        seen_en_norm_texts.add(ntext)

        en_merged.append({
            "source_file": "member_2_en",
            "orig_doc_id": r["doc_id"],
            "language": "en",
            "platform": plat,
            "query_cluster": qc,
            "post_year": yr,
            "year_verified": "true",
            "is_search_card": "false",
            "source_url": curl,
            "title_clean": clean_title(raw_title),
            "text_clean": text_clean,
            "char_len": len(text_clean),
        })

    for idx, rec in enumerate(en_merged, start=1):
        rec["merged_doc_id"] = f"EN_{idx:04d}"

    fieldnames = [
        "merged_doc_id", "source_file", "orig_doc_id", "language", "platform",
        "query_cluster", "post_year", "year_verified", "is_search_card",
        "source_url", "title_clean", "text_clean", "char_len",
    ]

    def write_csv(path: Path, records: List[Dict[str, object]]) -> None:
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(records)

    write_csv(BASE / "merged_zh_corpus.csv", zh_merged)
    all_merged = zh_merged + en_merged
    write_csv(BASE / "merged_all_corpus.csv", all_merged)

    # Summary stats
    audit["stage1_merged_counts"] = {
        "zh_total": len(zh_merged),
        "zh_from_member_1_zh": sum(1 for r in zh_merged if r["source_file"] == "member_1_zh"),
        "zh_from_member_1_zh_2": sum(1 for r in zh_merged if r["source_file"] == "member_1_zh_2"),
        "zh_platforms": dict(Counter(r["platform"] for r in zh_merged)),
        "zh_query_clusters": dict(sorted(Counter(r["query_cluster"] for r in zh_merged).items())),
        "zh_year_verified_count": sum(1 for r in zh_merged if r["year_verified"] == "true"),
        "en_total": len(en_merged),
        "en_platforms": dict(Counter(r["platform"] for r in en_merged)),
        "en_query_clusters": dict(sorted(Counter(r["query_cluster"] for r in en_merged).items())),
        "all_total": len(all_merged),
    }
    audit["drops"] = dict(audit["drops"])

    (BASE / "merge_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit["stage0_raw_counts"], indent=2))
    print("Drops:", json.dumps(audit["drops"], indent=2))
    print("PII redactions:", json.dumps(audit["pii_redactions"], indent=2))
    print("Stage 1 merged:", json.dumps(audit["stage1_merged_counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
