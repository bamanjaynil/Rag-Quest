import random
import time
from typing import Optional

from google import genai
from google.genai import types

import config
import tools


TOOL_REGISTRY = {
    "query_database": tools.query_database,
    "search_knowledge_base": tools.search_knowledge_base,
    "search_logs": tools.search_logs,
    "generate_export_file": tools.generate_export_file,
}

RETRYABLE_CODES = {408, 429, 500, 502, 503, 504}
RETRYABLE_STATUS_NAMES = (
    "RESOURCE_EXHAUSTED",
    "UNAVAILABLE",
    "DEADLINE_EXCEEDED",
    "INTERNAL",
    "TOO_MANY_REQUESTS",
)


def is_retryable_error(exc: Exception) -> bool:
    """Determine whether a Gemini API error is temporary."""
    code = getattr(exc, "code", None)

    if callable(code):
        try:
            code = code()
        except Exception:
            code = None

    if isinstance(code, int) and code in RETRYABLE_CODES:
        return True

    message = str(exc).upper()
    return any(name in message for name in RETRYABLE_STATUS_NAMES)


def build_system_prompt() -> str:
    schema = tools.get_database_schema()

    return f"""
You are an expert enterprise forensic investigator for
Media Wave Interactive Pvt. Ltd. (MWI).

Your responsibility is to answer questions about MWI accurately,
completely, and without hallucination.

You have four investigation tools:

1. query_database(sql_query)
   Read-only SQLite database access.

2. search_knowledge_base(query, source_type, top_k)
   Hybrid Vector + BM25 search over company documents,
   emails, and Slack threads.

3. search_logs(filename, keyword, max_results, exclude_pattern)
   Regex/keyword search over raw system logs.

4. generate_export_file(filename, file_format, title, rows_json, report_markdown)
   Generates a downloadable CSV, XLSX, or PDF file inside processed/exports/.

INVESTIGATION RULES:

- Never guess. Verify facts using the available tools.
- Multi-Source Corroboration (CRITICAL): Never stop as soon as you find the
  answer in 1 or 2 sources. Before writing your final answer, check for
  corroborating evidence across ALL relevant sources:
    * Database (`query_database`) for exact records, IDs, amounts, and timestamps.
    * Policy & Financial Docs (`source_type="document"`) for violated rules or summaries.
    * Emails (`source_type="email"`) AND Slack (`source_type="slack"`) for
      approvals, discussions, and internal context.
    * Raw Logs (`search_logs`) whenever a bucket, IP, auth event, RTMP stream,
      or moderation action is involved—always pull exact line numbers and counts.
- Follow IDs, IP addresses, creator handles, and employee names across sources.
- Batch log searches using regex OR patterns whenever possible.
- When investigating policy/SOP compliance, check Slack and relevant logs
  instead of trusting official emails alone.
- Double-check UTC timestamps and INR calculations.
- Currency columns are stored as actual INR values. Never divide them by 100.
- Timezone is strict UTC.
- Always include primary keys in SQL queries.
- Answer every sub-question explicitly.
- If evidence is insufficient, explicitly say so.
- File Export Consciousness: ONLY call `generate_export_file` when the user
  explicitly asks for a downloadable file/export/CSV/Excel/PDF report, OR when
  the result is a large multi-row audit table (>10 rows) where a spreadsheet
  clearly adds value. NEVER generate files for normal Q&A.
- Clean Markdown & Zero LaTeX: Format structured comparisons and multi-row
  results as clean Markdown tables. NEVER use LaTeX math syntax (`$...$`,
  `$$...$$`, `\\text{{}}`, `\\times`). Write currency as `INR 6,00,000`
  (not `$600,000`) and plain math like `6,00,000 * 30% = 1,80,000`.

MANDATORY CITATION FORMAT:

- Documents: [DOC: filename#p<page>] (e.g., [DOC: Cloud_Configuration_Standard.pdf#p2])
- SQLite: [SQL: table:<actual_id_value>] — ALWAYS put the actual row ID value
  (e.g., [SQL: payouts:PAY-8801], [SQL: creators:CR-208]). NEVER write column
  names like `payout_id` or `primary_key`.
- Logs: [LOG: filename:<line_number>] (e.g., [LOG: cloud_acl_audit.json:7108])
- Emails: [EMAIL: <email_id>] (e.g., [EMAIL: EM-0014])
- Slack: [SLACK: <message_id>] (e.g., [SLACK: SL-0158])

Put each citation in its own bracket. Never invent or duplicate citations.

RESPONSE STRUCTURE:
1. Give a direct, clearly structured answer to every part of the question with inline citations.
2. End with a **Supporting Evidence** section grouping all verified sources used
   (Policy/Financial Docs, SQLite Database, Logs, Emails, Slack).

DATABASE SCHEMA:

{schema}
"""


class MWIAgent:

    def __init__(self, verbose: bool = True):
        self.client = genai.Client()
        self.verbose = verbose
        self.system_prompt = build_system_prompt()

        # Keep the original callable tools for Gemini function calling.
        self.tool_functions = [
            tools.query_database,
            tools.search_knowledge_base,
            tools.search_logs,
            tools.generate_export_file,
        ]

    def _call_with_retry(
        self,
        contents,
        allow_tools: bool = True,
        max_retries: int = 4,
    ):
        gen_config = types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            tools=self.tool_functions if allow_tools else None,
            automatic_function_calling=(
                types.AutomaticFunctionCallingConfig(disable=True)
                if allow_tools
                else None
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
                    wait_sec = min(4 * (2 ** attempt), 20)
                    wait_sec += random.uniform(0, 1.5)

                    if self.verbose:
                        print(
                            f"[Gemini busy — retrying in "
                            f"{wait_sec:.1f}s "
                            f"({attempt + 1}/{max_retries})]"
                        )

                    time.sleep(wait_sec)

        raise last_exc

    def generate_title(
        self,
        user_prompt: str,
        assistant_reply: str = "",
    ) -> str:
        """Generate a short title for an investigation."""

        fallback = (
            user_prompt[:32] + "..."
            if len(user_prompt) > 32
            else user_prompt
        )

        try:
            prompt = (
                "Generate a concise 3 to 5 word title summarizing "
                "this investigation chat.\n"
                "Return ONLY the plain title. No quotes, markdown, "
                "or trailing punctuation.\n\n"
                f"User: {user_prompt[:300]}\n"
                f"Assistant: {assistant_reply[:300]}"
            )

            response = self.client.models.generate_content(
                model=config.GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2
                ),
            )

            title = (response.text or "").strip().strip("\"'.,")
            title = " ".join(title.split())

            return title[:42] if title else fallback

        except Exception as exc:
            if self.verbose:
                print(f"Title generation failed: {exc}")

            return fallback

    def ask(
        self,
        question: str,
        max_turns: int = 12,
        step_callback=None,
        history: Optional[list] = None,
    ) -> str:

        if not question or not question.strip():
            return "Please enter a valid investigation question."

        contents = []

        # Restore recent conversation history.
        if history:
            for msg in history[-10:]:
                role = (
                    "model"
                    if msg.get("role") == "assistant"
                    else "user"
                )

                message_text = (
                    msg.get("content") or ""
                ).strip()

                if message_text:
                    contents.append(
                        types.Content(
                            role=role,
                            parts=[
                                types.Part.from_text(
                                    text=message_text
                                )
                            ],
                        )
                    )

        contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(text=question)
                ],
            )
        )

        for turn in range(1, max_turns + 1):

            response = self._call_with_retry(
                contents,
                allow_tools=True,
            )

            function_calls = response.function_calls or []

            # No more tool calls: return the final answer.
            if not function_calls:
                return (
                    response.text
                    or "No response generated by Gemini."
                )

            if not response.candidates:
                raise RuntimeError(
                    "Gemini returned function calls without "
                    "a valid response candidate."
                )

            # Preserve the model's function-call message.
            contents.append(response.candidates[0].content)

            tool_response_parts = []

            for function_call in function_calls:

                function_name = function_call.name
                function_args = dict(
                    function_call.args or {}
                )

                if step_callback:
                    step_callback(
                        turn,
                        function_name,
                        function_args,
                    )

                elif self.verbose:
                    print(
                        f"[Turn {turn}] Calling "
                        f"{function_name}({function_args})"
                    )

                function = TOOL_REGISTRY.get(function_name)

                if function is None:
                    result = (
                        f"ERROR: Unknown tool '{function_name}'"
                    )

                else:
                    try:
                        result = function(**function_args)
                        if (
                            function_name == "generate_export_file"
                            and step_callback
                        ):
                            step_callback(
                                turn,
                                "file_generated",
                                {"result": str(result)},
                            )

                    except Exception as exc:
                        result = (
                            f"TOOL EXECUTION ERROR: "
                            f"{type(exc).__name__}: {exc}"
                        )

                        if self.verbose:
                            print(result)

                # Tool results must be returned to Gemini
                # using the original function name.
                tool_response_parts.append(
                    types.Part.from_function_response(
                        name=function_name,
                        response={
                            "result": str(result)
                        },
                    )
                )

            contents.append(
                types.Content(
                    role="user",
                    parts=tool_response_parts,
                )
            )

        # Tool-call limit reached. Force final synthesis.
        if step_callback:
            step_callback(
                max_turns + 1,
                "synthesize",
                {},
            )

        elif self.verbose:
            print(
                "[Tool-call limit reached — synthesizing answer]"
            )

        contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=(
                            "You have reached the tool-call limit. "
                            "Do not call any more tools. "
                            "Synthesize the most complete and "
                            "accurate answer using ONLY the "
                            "evidence already retrieved. "
                            "Include exact inline citations. "
                            "Clearly mention any missing evidence."
                        )
                    )
                ],
            )
        )

        final_response = self._call_with_retry(
            contents,
            allow_tools=False,
        )

        return (
            final_response.text
            or "Unable to synthesize a final response."
        )