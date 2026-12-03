import pandas as pd
from fpdf import FPDF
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


def search_logs(
    filename: str,
    keyword: str,
    max_results: int = 25,
    exclude_pattern: str = "",
) -> str:
    """
    Searches raw log files line-by-line (case-insensitive regex) and returns exact 1-based
    line citations: [LOG: <filename>:<line_number>].
    - filename: cloud_acl_audit.json, auth_access.log, moderation_audit.log, or rtmp_ingest.log
    - keyword: regex pattern. Batch multiple IDs/IPs/terms in ONE call using '|' (e.g. '10.42.8.87|10.42.9.12').
    - exclude_pattern: optional regex to filter out noisy routine lines (e.g. 'GET_OBJECT.*Authorized').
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

    ex_pattern = None
    if exclude_pattern:
        try:
            ex_pattern = re.compile(exclude_pattern, re.IGNORECASE)
        except re.error:
            ex_pattern = re.compile(re.escape(exclude_pattern), re.IGNORECASE)

    matches = []
    total_matches = 0
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line_num, line in enumerate(f, start=1):
            if pattern.search(line):
                if ex_pattern and ex_pattern.search(line):
                    continue
                total_matches += 1
                if len(matches) < max_results:
                    matches.append(f"[LOG: {fname}:{line_num}] {line.strip()}")

    if not matches:
        return f"No matches for '{keyword}' in {fname}."

    header = f"Found {total_matches} total match(es) in {fname} (showing first {len(matches)}):\n"
    return header + "\n".join(matches)

def _safe_pdf_text(text: str) -> str:
    """Sanitizes Unicode symbols so FPDF's built-in fonts never crash."""
    replacements = {
        "₹": "INR ",
        "—": "-",
        "–": "-",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "•": "-",
        "→": "->",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


def generate_export_file(
    filename: str,
    file_format: str,
    title: str = "MWI Forensic Investigation Report",
    rows_json: str = "",
    report_markdown: str = "",
) -> str:
    """
    Generates a downloadable CSV, XLSX, or PDF file inside processed/exports/.
    ONLY call this tool when the user explicitly requests a downloadable file/export/report
    (e.g., 'export to CSV', 'give me an Excel file', 'generate a PDF report') OR when
    presenting a large structured dataset/audit table that clearly warrants a file download.
    - filename: base name without extension (e.g., 'q3_payout_audit')
    - file_format: 'csv', 'xlsx', or 'pdf'
    - title: report title (used for PDF header)
    - rows_json: JSON array of objects (required for 'csv' and 'xlsx', optional for 'pdf')
    - report_markdown: plain text / markdown narrative (used for 'pdf')
    """
    fmt = (file_format or "").strip().lower().lstrip(".")
    if fmt not in {"csv", "xlsx", "pdf"}:
        return "ERROR: file_format must be 'csv', 'xlsx', or 'pdf'."

    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(filename).stem).strip("_") or "mwi_export"
    export_dir = config.PROCESSED_DIR / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    out_path = export_dir / f"{safe_name}.{fmt}"

    try:
        if fmt in {"csv", "xlsx"}:
            if not rows_json:
                return "ERROR: rows_json (a JSON list of objects) is required for csv/xlsx export."
            rows = json.loads(rows_json)
            if not isinstance(rows, list) or not rows:
                return "ERROR: rows_json must be a non-empty JSON array of objects."
            df = pd.DataFrame(rows)
            if fmt == "csv":
                df.to_csv(out_path, index=False, encoding="utf-8-sig")
            else:
                df.to_excel(out_path, index=False, engine="openpyxl")

        elif fmt == "pdf":
            pdf = FPDF()
            pdf.set_auto_page_break(auto=True, margin=15)
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 15)
            pdf.multi_cell(0, 8, _safe_pdf_text(title))
            pdf.ln(3)

            if report_markdown:
                pdf.set_font("Helvetica", "", 10)
                for line in report_markdown.splitlines():
                    cleaned = re.sub(r"[#*_`]+", "", line).strip()
                    if not cleaned:
                        pdf.ln(3)
                    else:
                        pdf.multi_cell(0, 6, _safe_pdf_text(cleaned))

            if rows_json:
                try:
                    rows = json.loads(rows_json)
                    if isinstance(rows, list) and rows:
                        pdf.ln(4)
                        pdf.set_font("Helvetica", "B", 11)
                        pdf.cell(0, 7, "Structured Data Summary", ln=True)
                        pdf.set_font("Helvetica", "", 9)
                        for idx, row in enumerate(rows[:100], start=1):
                            row_str = " | ".join(f"{k}: {v}" for k, v in row.items())
                            pdf.multi_cell(0, 5, _safe_pdf_text(f"{idx}. {row_str}"))
                except json.JSONDecodeError:
                    pass

            pdf.output(str(out_path))

    except Exception as exc:
        return f"EXPORT ERROR: {exc}"

    return json.dumps(
        {
            "status": "success",
            "file_path": str(out_path),
            "filename": out_path.name,
            "format": fmt,
        }
    )