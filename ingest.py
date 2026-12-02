import json
import pickle
import re
import shutil
import sqlite3
from collections import defaultdict
from pathlib import Path

import chromadb
import docx
import pandas as pd
import pdfplumber
from sentence_transformers import SentenceTransformer

import config


def split_text_with_overlap(text: str, chunk_size: int, overlap: int) -> list[str]:
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            # Prefer breaking on paragraph or newline boundary
            break_pos = text.rfind("\n\n", start + chunk_size // 2, end)
            if break_pos == -1:
                break_pos = text.rfind("\n", start + chunk_size // 2, end)
            if break_pos == -1:
                break_pos = text.rfind(" ", start + chunk_size // 2, end)
            if break_pos != -1:
                end = break_pos

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(text):
            break
        start = max(end - overlap, start + 1)

    return chunks


def build_working_database() -> None:
    print("\n[1/5] Building working SQLite database...")
    if not config.DATABASE_SRC.exists():
        raise FileNotFoundError(f"Source DB missing: {config.DATABASE_SRC}")

    shutil.copy2(config.DATABASE_SRC, config.WORKING_DB_PATH)
    conn = sqlite3.connect(config.WORKING_DB_PATH)

    # Import payment_gateway.csv
    pg_csv = config.LOGS_DIR / "payment_gateway.csv"
    df_pg = pd.read_csv(pg_csv, dtype=str).fillna("")
    df_pg["amount_inr"] = df_pg["amount_inr"].astype(float)
    df_pg.to_sql("payment_gateway_logs", conn, if_exists="replace", index=False)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pg_txn ON payment_gateway_logs(txn_id)")

    # Import gifting_events.csv
    gift_csv = config.LOGS_DIR / "gifting_events.csv"
    df_gift = pd.read_csv(gift_csv, dtype=str).fillna("")
    df_gift["amount_inr"] = df_gift["amount_inr"].astype(float)
    df_gift.to_sql("gifting_events", conn, if_exists="replace", index=False)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_gift_creator ON gifting_events(creator_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_gift_viewer ON gifting_events(viewer_id)")

    conn.commit()
    conn.close()
    print("  -> Imported payment_gateway_logs and gifting_events into mwi_working.db")


def format_table(table: list[list]) -> str:
    rows = []
    for row in table:
        cleaned = [str(cell).replace("\n", " ").strip() if cell is not None else "" for cell in row]
        if any(cleaned):
            rows.append(" | ".join(cleaned))
    return "\n".join(rows)


def load_documents() -> list[dict]:
    print("\n[2/5] Parsing documents/ folder...")
    chunks = []

    for path in sorted(config.DOCUMENTS_DIR.iterdir()):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        fname = path.name

        if ext == ".pdf":
            with pdfplumber.open(path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    citation = f"[DOC: {fname}#p{page_num}]"
                    raw_text = page.extract_text() or ""
                    tables = page.extract_tables() or []
                    table_blocks = [format_table(t) for t in tables if format_table(t)]

                    combined = raw_text.strip()
                    if table_blocks:
                        combined += "\n\n[EXTRACTED TABLES]\n" + "\n---\n".join(table_blocks)

                    for idx, piece in enumerate(
                        split_text_with_overlap(combined, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
                    ):
                        chunks.append({
                            "id": f"doc_{fname}_p{page_num}_{idx}",
                            "text": f"{citation}\n{piece}",
                            "metadata": {
                                "source_type": "document",
                                "filename": fname,
                                "citation": citation,
                            },
                        })

        elif ext == ".docx":
            doc_obj = docx.Document(path)
            citation = f"[DOC: {fname}]"
            parts = [p.text.strip() for p in doc_obj.paragraphs if p.text.strip()]
            for tbl in doc_obj.tables:
                rows = []
                for row in tbl.rows:
                    rows.append(" | ".join(c.text.replace("\n", " ").strip() for c in row.cells))
                if rows:
                    parts.append("[TABLE]\n" + "\n".join(rows))

            combined = "\n\n".join(parts)
            for idx, piece in enumerate(
                split_text_with_overlap(combined, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
            ):
                chunks.append({
                    "id": f"doc_{fname}_{idx}",
                    "text": f"{citation}\n{piece}",
                    "metadata": {
                        "source_type": "document",
                        "filename": fname,
                        "citation": citation,
                    },
                })

        elif ext in {".md", ".txt"}:
            citation = f"[DOC: {fname}]"
            combined = path.read_text(encoding="utf-8")
            for idx, piece in enumerate(
                split_text_with_overlap(combined, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
            ):
                chunks.append({
                    "id": f"doc_{fname}_{idx}",
                    "text": f"{citation}\n{piece}",
                    "metadata": {
                        "source_type": "document",
                        "filename": fname,
                        "citation": citation,
                    },
                })

    print(f"  -> Created {len(chunks)} document chunks")
    return chunks


def load_emails() -> list[dict]:
    print("\n[3/5] Parsing emails and attachments...")
    chunks = []
    emails_file = config.EMAILS_DIR / "emails.json"
    emails = json.loads(emails_file.read_text(encoding="utf-8"))

    for em in emails:
        eid = em["email_id"]
        citation = f"[EMAIL: {eid}]"
        recipients = ", ".join(em.get("recipients", []))
        cc = ", ".join(em.get("cc", []))
        attachments = ", ".join(em.get("attachments", []))

        header = (
            f"{citation} Thread: {em.get('thread_id', '')} | Date: {em.get('timestamp_utc', '')}\n"
            f"From: {em.get('sender', '')} | To: {recipients}"
            + (f" | CC: {cc}" if cc else "")
            + (f"\nAttachments: {attachments}" if attachments else "")
            + f"\nSubject: {em.get('subject', '')}\n"
        )
        body = em.get("body", "").strip()

        # Keep full email intact unless unusually long
        body_pieces = split_text_with_overlap(body, 1600, 150) or [body]
        for idx, piece in enumerate(body_pieces):
            chunks.append({
                "id": f"email_{eid}_{idx}",
                "text": f"{header}\n{piece}",
                "metadata": {
                    "source_type": "email",
                    "filename": "emails.json",
                    "citation": citation,
                },
            })

    # Parse attachment files
    att_dir = config.EMAILS_DIR / "attachments"
    if att_dir.exists():
        for path in sorted(att_dir.iterdir()):
            if path.is_file():
                citation = f"[DOC: emails/attachments/{path.name}]"
                text = path.read_text(encoding="utf-8")
                for idx, piece in enumerate(
                    split_text_with_overlap(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
                ):
                    chunks.append({
                        "id": f"att_{path.name}_{idx}",
                        "text": f"{citation}\n{piece}",
                        "metadata": {
                            "source_type": "email",
                            "filename": path.name,
                            "citation": citation,
                        },
                    })

    print(f"  -> Created {len(chunks)} email/attachment chunks")
    return chunks


def load_slack() -> list[dict]:
    print("\n[4/5] Parsing and threading Slack messages...")
    users = json.loads((config.SLACK_DIR / "users.json").read_text(encoding="utf-8"))
    messages = json.loads((config.SLACK_DIR / "messages.json").read_text(encoding="utf-8"))

    user_lookup = {}
    for u in users:
        user_lookup[u["user_id"]] = (
            f"{u['name']} ({u['emp_id']}, {u['role']}, {u['department']})"
        )

    # Group by (channel_name, thread_ts) to preserve full conversations
    threads = defaultdict(list)
    for msg in messages:
        channel_name = msg.get("channel_name") or msg.get("channel_id") or "unknown"
        thread_ts = msg.get("thread_ts") or msg.get("timestamp_utc") or ""
        threads[(channel_name, thread_ts)].append(msg)

    chunks = []
    for t_idx, ((channel_name, thread_ts), thread_msgs) in enumerate(sorted(threads.items())):
        thread_msgs.sort(key=lambda m: m.get("timestamp_utc") or "")
        lines = [f"Slack Thread in {channel_name} (started {thread_ts}):"]

        for m in thread_msgs:
            mid = m["message_id"]
            sender = user_lookup.get(m["user_id"], f"{m['user_id']} ({m.get('emp_id', '')})")
            lines.append(f"[SLACK: {mid}] [{m['timestamp_utc']}] {sender}: {m['text']}")

        # Pack lines into chunks <= 1100 chars so every line keeps its exact [SLACK: SL-XXXX] tag
        current_lines = [lines[0]]
        current_len = len(lines[0])
        sub_idx = 0

        for line in lines[1:]:
            if current_len + len(line) + 1 > 1100 and len(current_lines) > 1:
                chunks.append({
                    "id": f"slack_t{t_idx}_{sub_idx}",
                    "text": "\n".join(current_lines),
                    "metadata": {
                        "source_type": "slack",
                        "filename": "messages.json",
                        "citation": channel_name,
                    },
                })
                sub_idx += 1
                current_lines = [lines[0], line]
                current_len = len(lines[0]) + len(line)
            else:
                current_lines.append(line)
                current_len += len(line) + 1

        if len(current_lines) > 1:
            chunks.append({
                "id": f"slack_t{t_idx}_{sub_idx}",
                "text": "\n".join(current_lines),
                "metadata": {
                    "source_type": "slack",
                    "filename": "messages.json",
                    "citation": channel_name,
                },
            })

    print(f"  -> Created {len(chunks)} Slack thread chunks")
    return chunks


def build_indexes(all_chunks: list[dict]) -> None:
    print(f"\n[5/5] Embedding {len(all_chunks)} chunks and building ChromaDB + BM25...")
    model = SentenceTransformer(config.EMBEDDING_MODEL)
    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True).tolist()

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    existing = [col.name for col in client.list_collections()]
    if config.CHROMA_COLLECTION in existing:
        client.delete_collection(config.CHROMA_COLLECTION)

    collection = client.create_collection(
        name=config.CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    batch_size = 500
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i : i + batch_size]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
            embeddings=embeddings[i : i + batch_size],
        )

    # Save tokenized corpus for BM25
    tokenized_corpus = [re.findall(r"[a-zA-Z0-9_.-]+", c["text"].lower()) for c in all_chunks]
    with open(config.BM25_PATH, "wb") as f:
        pickle.dump({"chunks": all_chunks, "tokenized_corpus": tokenized_corpus}, f)

    print("  -> ChromaDB and BM25 indexes saved successfully.")


def verify_ingestion(all_chunks: list[dict]) -> None:
    print("\n" + "=" * 75)
    print("VERIFICATION GATE: INGESTION INTEGRITY CHECK")
    print("=" * 75)

    # 1. Verify SQLite tables
    conn = sqlite3.connect(config.WORKING_DB_PATH)
    tables = [
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
    ]
    print(f"SQLite Tables ({len(tables)}):")
    for t in tables:
        cnt = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"  - {t}: {cnt} rows")
    conn.close()
    assert len(tables) == 13, f"Expected 13 tables, got {len(tables)}"

    # 2. Verify chunk breakdown & citation prefixes
    by_type = defaultdict(int)
    for c in all_chunks:
        by_type[c["metadata"]["source_type"]] += 1
        assert any(
            tag in c["text"] for tag in ("[DOC:", "[EMAIL:", "[SLACK:")
        ), f"Missing citation tag in chunk {c['id']}"

    print(f"\nIndexed Chunks ({len(all_chunks)} total): {dict(by_type)}")
    assert by_type["document"] > 0 and by_type["email"] > 0 and by_type["slack"] > 0
    print("STATUS: ALL INGESTION CHECKS PASSED.")


def main() -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    build_working_database()
    all_chunks = load_documents() + load_emails() + load_slack()
    build_indexes(all_chunks)
    verify_ingestion(all_chunks)


if __name__ == "__main__":
    main()
