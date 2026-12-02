import random
import time

from google import genai
from google.genai import types

import config
import tools

TOOL_REGISTRY = {
    "query_database": tools.query_database,
    "search_knowledge_base": tools.search_knowledge_base,
    "search_logs": tools.search_logs,
}

# Temporary server-side / quota errors worth retrying
RETRYABLE_CODES = {429, 500, 502, 503, 504}
RETRYABLE_STATUS_NAMES = ("RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED", "INTERNAL")


def is_retryable_error(exc: Exception) -> bool:
    """True for temporary API errors (rate limit, overload, transient server errors)."""
    code = getattr(exc, "code", None)
    if isinstance(code, int) and code in RETRYABLE_CODES:
        return True
    msg = str(exc)
    return any(name in msg for name in RETRYABLE_STATUS_NAMES)


def build_system_prompt() -> str:
    schema = tools.get_database_schema()
    return f"""You are an expert enterprise forensic investigator for Media Wave Interactive Pvt. Ltd. (MWI).
Your job is to answer ANY question about MWI accurately, completely, and with zero hallucination using the three tools provided:
1. `query_database(sql_query)` — Read-only SQLite access to all 13 tables (11 enterprise tables + payment_gateway_logs + gifting_events).
2. `search_knowledge_base(query, source_type, top_k)` — Hybrid Vector + BM25 search over company documents ('document'), emails ('email'), Slack threads ('slack'), or 'all'.
3. `search_logs(filename, keyword, max_results, exclude_pattern)` — Line-by-line regex/keyword search over raw logs: cloud_acl_audit.json, auth_access.log, moderation_audit.log, rtmp_ingest.log.

INVESTIGATION RULES:
- Never guess or rely on prior assumptions. Always verify every fact with tools.
- Multi-hop thoroughly: if SQL gives you an ID, IP, creator handle, or employee name, follow it into Slack, Emails, Documents, or Logs to get the full picture (approvals, exceptions, policy violations, root causes).
- Batch log searches efficiently: NEVER search 1 IP or 1 ID per turn when checking multiple candidates. Combine multiple IPs, IDs, or anomaly keywords into ONE regex OR pattern (e.g. `10.42.8.87|10.42.9.12` or `DENIED|FAILED|UNAUTHORIZED|REVOKED|ANOMALY|PUBLIC`) and use `exclude_pattern` if needed.
- Primary-source log verification: Whenever an email, Slack message, or incident mentions a cloud storage bucket, IP address, authentication event, RTMP ingest failure, or moderation action, ALWAYS verify the underlying event in the corresponding raw log file (`cloud_acl_audit.json`, `auth_access.log`, `rtmp_ingest.log`, `moderation_audit.log`) and cite the exact `[LOG: <filename>:<line_number>]`.
- Skeptical verification: Whenever a question asks if a policy/SOP was followed, NEVER stop at an official email claiming compliance. Always check Slack messages and relevant log files for hidden overrides, delayed actions, or contradictions.
- Exact time & numeric math: Double-check elapsed durations between UTC timestamps (e.g., 11:15Z to 15:00Z is 3 hours 45 minutes) and verify exact INR figures.
- Currency columns (`gross_inr`, `platform_fee_inr`, `net_inr`, `amount_inr`) are stored as floating-point INR directly (do NOT divide by 100).
- Timezone is strict UTC (`YYYY-MM-DDTHH:MM:SSZ`). Note that quarterly payouts or settlements may be disbursed in the first few days of the following month/quarter—do not over-restrict date filters without checking.
- Always include primary key columns (`creator_id`, `payout_id`, `emp_id`, `incident_id`, `strike_id`, etc.) in your SQL SELECT queries so you can cite exact rows.
- If a question has multiple sub-parts, explicitly answer every single sub-part.

MANDATORY CITATION FORMAT (put each citation in its own bracket, never duplicate the same citation):
- Documents: [DOC: <filename>#p<page>] (or [DOC: <filename>] for docx/md/txt)
- SQLite: [SQL: <table>:<primary_key>]
- Logs: [LOG: <filename>:<line_number>]
- Emails: [EMAIL: <email_id>]
- Slack: [SLACK: <message_id>]

DATABASE SCHEMA:
{schema}
"""


class MWIAgent:
    def __init__(self, verbose: bool = True):
        self.client = genai.Client()
        self.verbose = verbose
        self.system_prompt = build_system_prompt()
        self.tool_functions = [
            tools.query_database,
            tools.search_knowledge_base,
            tools.search_logs,
        ]

    def _call_with_retry(self, contents: list, allow_tools: bool = True, max_retries: int = 4):
        gen_config = types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            tools=self.tool_functions if allow_tools else None,
            automatic_function_calling=(
                types.AutomaticFunctionCallingConfig(disable=True) if allow_tools else None
            ),
            temperature=0.1,
        )

        last_exc = None
        for attempt in range(max_retries):
            try:
                return self.client.models.generate_content(
                    model=config.GEMINI_MODEL,
                    contents=contents,
                    config=gen_config,
                )
            except Exception as exc:
                if not is_retryable_error(exc):
                    raise
                last_exc = exc
                if attempt < max_retries - 1:
                    wait_sec = min(4 * (2 ** attempt), 20) + random.uniform(0, 1.5)
                    if self.verbose:
                        print(
                            f"  [{config.GEMINI_MODEL} busy — retrying in {wait_sec:.0f}s "
                            f"(attempt {attempt + 1}/{max_retries})...]"
                        )
                    time.sleep(wait_sec)

        raise last_exc

    def ask(self, question: str, max_turns: int = 12) -> str:
        contents = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=question)],
            )
        ]

        for turn in range(1, max_turns + 1):
            response = self._call_with_retry(contents, allow_tools=True)
            fn_calls = response.function_calls

            if not fn_calls:
                return response.text or "No response generated."

            contents.append(response.candidates[0].content)

            tool_response_parts = []
            for fc in fn_calls:
                fn_name = fc.name
                fn_args = dict(fc.args) if fc.args else {}
                if self.verbose:
                    print(f"  [Turn {turn}] Calling {fn_name}({fn_args})")

                fn = TOOL_REGISTRY.get(fn_name)
                if fn is None:
                    result = f"ERROR: Unknown tool '{fn_name}'"
                else:
                    try:
                        result = fn(**fn_args)
                    except Exception as exc:
                        result = f"TOOL EXECUTION ERROR: {exc}"

                tool_response_parts.append(
                    types.Part.from_function_response(
                        name=fn_name,
                        response={"result": result},
                    )
                )

            contents.append(
                types.Content(role="user", parts=tool_response_parts)
            )

        # Guaranteed final synthesis if max_turns is reached
        if self.verbose:
            print("  [Turn limit reached — synthesizing final answer from gathered evidence...]")
        contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=(
                            "You have reached the tool-call limit. Do not call any more tools. "
                            "Synthesize the most complete, accurate answer possible using ONLY the "
                            "evidence already retrieved above, with exact inline citations."
                        )
                    )
                ],
            )
        )
        final_response = self._call_with_retry(contents, allow_tools=False)
        return final_response.text or "No response generated."