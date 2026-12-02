import json
import pickle
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import config

# Lazy-loaded singletons so repeated tool calls are instant
_EMBED_MODEL = None
_CHROMA_COLLECTION = None
_BM25_INDEX = None
_BM25_CHUNKS = None

ALLOWED_LOG_FILES = {
    "cloud_acl_audit.json",
    "auth_access.log",
    "moderation_audit.log",
    "rtmp_ingest.log",
}


def _init_retrieval() -> None:
    global _EMBED_MODEL, _CHROMA_COLLECTION, _BM25_INDEX, _BM25_CHUNKS
    if _EMBED_MODEL is None:
        _EMBED_MODEL = SentenceTransformer(config.EMBEDDING_MODEL)
    if _CHROMA_COLLECTION is None:
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        _CHROMA_COLLECTION = client.get_collection(name=config.CHROMA_COLLECTION)
    if _BM25_INDEX is None:
        with open(config.BM25_PATH, "rb") as f:
            data = pickle.load(f)
        _BM25_CHUNKS = data["chunks"]
        _BM25_INDEX = BM25Okapi(data["tokenized_corpus"])


def get_database_schema() -> str:
    """Returns CREATE TABLE statements for all 13 tables in mwi_working.db."""
    conn = sqlite3.connect(
        f"file:{config.WORKING_DB_PATH.resolve().as_posix()}?mode=ro", uri=True
    )
    rows = conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name"
    ).fetchall()
    conn.close()
    return "\n\n".join(f"-- Table: {name}\n{sql};" for name, sql in rows if sql)


def query_database(sql_query: str) -> str:
    """
    Executes a read-only SQL SELECT query on mwi_working.db (which contains all 11
    enterprise tables plus payment_gateway_logs and gifting_events).
    Always include primary key columns (e.g., creator_id, payout_id, emp_id) for [SQL: table:pk] citations.
    """
    cleaned = sql_query.strip().rstrip(";")
    first_word = cleaned.split(None, 1)[0].upper() if cleaned else ""
    if first_word not in {"SELECT", "WITH"}:
        return "ERROR: Only read-only SELECT or WITH queries are permitted."

    try:
        conn = sqlite3.connect(
            f"file:{config.WORKING_DB_PATH.resolve().as_posix()}?mode=ro", uri=True
        )
        conn.row_factory = sqlite3.Row
        cursor = conn.execute(cleaned)
        rows = [dict(r) for r in cursor.fetchmany(51)]
        conn.close()
    except sqlite3.Error as exc:
        return f"SQL ERROR: {exc}\nFix your SQL query and try again."

    if not rows:
        return "Query succeeded but returned 0 rows."

    truncated = len(rows) > 50
    display_rows = rows[:50]
    output = json.dumps(display_rows, indent=2, ensure_ascii=False)
    if truncated:
        output += "\n\n[NOTE: Output truncated to 50 rows. Add WHERE or LIMIT clauses to narrow results.]"
    return output


def search_knowledge_base(query: str, source_type: str = "all", top_k: int = 8) -> str:
    """
    Hybrid search (Vector + BM25 with Reciprocal Rank Fusion) over company documents,
    emails, and Slack threads.
    - source_type: 'all', 'document', 'email', or 'slack'
    - top_k: number of top chunks to return (default 8, max 15)
    """
    _init_retrieval()
    source_type = (source_type or "all").strip().lower()
    if source_type not in {"all", "document", "email", "slack"}:
        source_type = "all"
    top_k = max(1, min(int(top_k), 15))

    fetch_n = 20
    rrf_scores = defaultdict(float)
    chunk_lookup = {}

    # 1. Vector search (ChromaDB)
    q_emb = _EMBED_MODEL.encode([query], normalize_embeddings=True).tolist()
    where_filter = None if source_type == "all" else {"source_type": source_type}
    vec_res = _CHROMA_COLLECTION.query(
        query_embeddings=q_emb,
        n_results=fetch_n,
        where=where_filter,
    )
    vec_ids = vec_res["ids"][0] if vec_res and vec_res.get("ids") else []
    vec_docs = vec_res["documents"][0] if vec_res and vec_res.get("documents") else []
    for rank, (cid, doc_text) in enumerate(zip(vec_ids, vec_docs), start=1):
        rrf_scores[cid] += 1.0 / (60 + rank)
        chunk_lookup[cid] = doc_text

    # 2. Keyword search (BM25)
    q_tokens = re.findall(r"[a-zA-Z0-9_.-]+", query.lower())
    if q_tokens:
        scores = _BM25_INDEX.get_scores(q_tokens)
        scored_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )
        bm25_rank = 0
        for idx in scored_indices:
            if scores[idx] <= 0:
                break
            chunk = _BM25_CHUNKS[idx]
            if source_type != "all" and chunk["metadata"]["source_type"] != source_type:
                continue
            bm25_rank += 1
            cid = chunk["id"]
            rrf_scores[cid] += 1.0 / (60 + bm25_rank)
            chunk_lookup[cid] = chunk["text"]
            if bm25_rank >= fetch_n:
                break

    if not rrf_scores:
        return f"No matching chunks found for query='{query}' (source_type='{source_type}')."

    ranked_ids = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)[:top_k]
    results = []
    for i, cid in enumerate(ranked_ids, start=1):
        results.append(f"--- Result {i} ---\n{chunk_lookup[cid]}")
    return "\n\n".join(results)


def search_logs(filename: str, keyword: str, max_results: int = 25) -> str:
    """
    Searches raw log files line-by-line (case-insensitive substring or regex) and returns
    exact 1-based line citations: [LOG: <filename>:<line_number>].
    Allowed filenames: cloud_acl_audit.json, auth_access.log, moderation_audit.log, rtmp_ingest.log
    """
    fname = Path(filename).name
    if fname not in ALLOWED_LOG_FILES:
        return (
            f"ERROR: Invalid log filename '{filename}'. "
            f"Allowed files: {sorted(ALLOWED_LOG_FILES)}"
        )

    log_path = config.LOGS_DIR / fname
    if not log_path.exists():
        return f"ERROR: Log file not found at {log_path}"

    max_results = max(1, min(int(max_results), 50))
    try:
        pattern = re.compile(keyword, re.IGNORECASE)
    except re.error:
        pattern = re.compile(re.escape(keyword), re.IGNORECASE)

    matches = []
    total_matches = 0
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line_num, line in enumerate(f, start=1):
            if pattern.search(line):
                total_matches += 1
                if len(matches) < max_results:
                    matches.append(f"[LOG: {fname}:{line_num}] {line.strip()}")

    if not matches:
        return f"No matches for '{keyword}' in {fname}."

    header = f"Found {total_matches} total match(es) in {fname} (showing first {len(matches)}):\n"
    return header + "\n".join(matches)


if __name__ == "__main__":
    print("=== VERIFICATION GATE: TOOLS LAYER ===")

    print("\n[Test 1: SQL Tool — Unverified Paid Payouts]")
    print(
        query_database(
            """
            SELECT p.payout_id, c.creator_id, c.handle, c.kyc_status, p.gross_inr, p.net_inr, p.paid_at, e.name AS approver
            FROM payouts p
            JOIN creators c ON p.creator_id = c.creator_id
            LEFT JOIN employees e ON p.approved_by = e.emp_id
            WHERE c.kyc_status != 'VERIFIED' AND p.status = 'PAID'
            """
        )
    )

    print("\n[Test 2: Hybrid Search — AetherStream in Slack & Emails]")
    print(search_knowledge_base("AetherStream payout approved", source_type="all", top_k=3))

    print("\n[Test 3: Log Search — Public/Exposed Buckets in cloud_acl_audit.json]")
    print(search_logs("cloud_acl_audit.json", "PUBLIC|EXPOSED|PII|SDK", max_results=5))