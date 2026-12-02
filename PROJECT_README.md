# MWI Enterprise Hybrid Agentic RAG — RAG Quest 2026

An end-to-end, multi-hop forensic RAG system built for the **Media Wave Interactive Pvt. Ltd. (`mwi_dataset`)** enterprise investigation challenge.

## Architecture
- **Relational SQL Engine (`processed/mwi_working.db`):** Read-only SQLite access across all 11 enterprise tables plus `payment_gateway.csv` and `gifting_events.csv` (13 tables total).
- **Hybrid Knowledge Base (`ChromaDB` + `BM25` + RRF):** Local `BAAI/bge-small-en-v1.5` embeddings combined with BM25 keyword search via Reciprocal Rank Fusion over all 30 documents (`.pdf`, `.docx`, `.md`, `.txt`), 200 emails + attachments, and 650 thread-grouped Slack messages.
- **Line-Indexed Log Inspector:** Regex-based search with exclusion filtering over `cloud_acl_audit.json`, `auth_access.log`, `moderation_audit.log`, and `rtmp_ingest.log` preserving exact 1-based line numbers.
- **Multi-Hop Tool-Calling Agent (`agent.py`):** Powered by Gemini (`google-genai` SDK) with automatic retry/backoff, skeptical cross-source verification, and mandatory inline citations (`[DOC:]`, `[SQL:]`, `[LOG:]`, `[EMAIL:]`, `[SLACK:]`).

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt