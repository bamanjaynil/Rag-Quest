import json
import os
import uuid
from datetime import datetime

import streamlit as st
import streamlit.components.v1 as components

import config
import ingest
from agent import MWIAgent


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MWI Forensic RAG Investigator",
    page_icon="🔍",
    layout="wide",
)

HISTORY_FILE = config.PROCESSED_DIR / "chat_history.json"

SAMPLE_QUESTIONS = [
    "Which creator received a major Q3 payout despite failing mandatory onboarding requirements? How much was paid, and who approved it?",
    "Which cloud storage bucket caused the PII and SDK exposure? What files were inside it, and which security standard did it violate?",
    "What happened in the HDFC fraud alert on November 17? Which creator and transactions were involved, and was there a fraud override?",
    "Which creator received a DMCA notice from Apex Audio, and did MWI follow every step of its DMCA SOP?",
]


# --------------------------------------------------
# CHAT HISTORY MANAGEMENT
# --------------------------------------------------

def load_all_chats() -> dict:
    """Load persistent chat history safely, skipping any empty chats."""
    if not HISTORY_FILE.exists():
        return {}

    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}

        valid_chats = {}
        for chat_id, chat in data.items():
            if not isinstance(chat, dict):
                continue

            messages = chat.get("messages", [])
            if not isinstance(messages, list):
                messages = []

            valid_messages = [
                msg for msg in messages
                if isinstance(msg, dict)
                and msg.get("role") in ("user", "assistant")
                and isinstance(msg.get("content"), str)
            ]

            if not valid_messages:
                continue

            valid_chats[chat_id] = {
                "title": str(chat.get("title", "New Investigation")),
                "updated_at": str(chat.get("updated_at", "")),
                "messages": valid_messages,
            }

        return valid_chats

    except (json.JSONDecodeError, OSError, TypeError) as exc:
        st.warning(f"Could not load chat history: {exc}")
        return {}


def save_all_chats(chats: dict) -> None:
    """Save chat history using an atomic file replacement."""
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    temp_file = HISTORY_FILE.with_suffix(".tmp")

    try:
        temp_file.write_text(
            json.dumps(chats, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temp_file, HISTORY_FILE)
    except OSError:
        if temp_file.exists():
            temp_file.unlink(missing_ok=True)
        raise


def start_blank_chat() -> None:
    """Reset to a clean draft screen and clear URL query param."""
    st.session_state["current_chat_id"] = None
    st.query_params.pop("chat", None)


# --------------------------------------------------
# KEYBOARD SHORTCUT (Ctrl + Shift + O)
# --------------------------------------------------

def inject_new_chat_shortcut() -> None:
    """Bind Ctrl+Shift+O (Cmd+Shift+O on Mac) to click the New Chat button."""
    components.html(
        """
        <script>
        (() => {
            const win = window.parent;
            const doc = win.document;

            if (win._mwiKeyHandler) {
                win.removeEventListener("keydown", win._mwiKeyHandler, true);
            }

            win._mwiKeyHandler = (e) => {
                const isMod = e.ctrlKey || e.metaKey;
                const isO = e.code === "KeyO" || (e.key && e.key.toLowerCase() === "o");

                if (isMod && e.shiftKey && !e.altKey && isO) {
                    e.preventDefault();
                    e.stopPropagation();

                    const buttons = Array.from(doc.querySelectorAll("button"));
                    const newChatBtn = buttons.find(
                        (btn) => btn.textContent && btn.textContent.includes("New Chat")
                    );
                    if (newChatBtn) {
                        newChatBtn.click();
                    }
                }
            };

            win.addEventListener("keydown", win._mwiKeyHandler, true);
        })();
        </script>
        """,
        height=0,
    )


# --------------------------------------------------
# AGENT INITIALIZATION
# --------------------------------------------------

@st.cache_resource(show_spinner="Initializing MWI Forensic Agent & Indexes...")
def load_agent() -> MWIAgent:
    """Initialize the database indexes and Gemini agent."""
    required_paths = [
        config.WORKING_DB_PATH,
        config.CHROMA_DIR,
        config.BM25_PATH,
    ]
    missing = [path for path in required_paths if not path.exists()]
    if missing:
        st.info("Some indexes are missing. Starting the ingestion process...")
        ingest.main()

    still_missing = [path for path in required_paths if not path.exists()]
    if still_missing:
        raise RuntimeError(
            "Ingestion completed, but required indexes are still missing: "
            + ", ".join(str(p) for p in still_missing)
        )

    return MWIAgent(verbose=False)


# --------------------------------------------------
# INVESTIGATION TRAIL FORMATTING
# --------------------------------------------------

def format_step(
    turn: int,
    fn_name: str,
    fn_args: dict,
) -> tuple[str, str | None, str]:
    if fn_name == "query_database":
        return (
            f"**Step {turn} — SQLite Query**",
            fn_args.get("sql_query", ""),
            "sql",
        )
    if fn_name == "search_knowledge_base":
        source = fn_args.get("source_type", "all")
        query = fn_args.get("query", "")
        return (
            f"**Step {turn} — Knowledge Base Search** (`{source}`): `{query}`",
            None,
            "text",
        )
    if fn_name == "search_logs":
        filename = fn_args.get("filename", "")
        keyword = fn_args.get("keyword", "")
        return (
            f"**Step {turn} — Log Scan** (`{filename}`): `{keyword}`",
            None,
            "text",
        )
    return (
        f"**Step {turn} — Synthesizing final report**",
        None,
        "text",
    )


# --------------------------------------------------
# INITIALIZE SESSION STATE
# --------------------------------------------------

inject_new_chat_shortcut()

if "chats" not in st.session_state:
    st.session_state["chats"] = load_all_chats()

if "current_chat_id" not in st.session_state:
    # Restore active chat on refresh via URL query param; otherwise start blank
    url_chat_id = st.query_params.get("chat")
    if url_chat_id and url_chat_id in st.session_state["chats"]:
        st.session_state["current_chat_id"] = url_chat_id
    else:
        st.session_state["current_chat_id"] = None
        if url_chat_id:
            st.query_params.pop("chat", None)
elif (
    st.session_state["current_chat_id"] is not None
    and st.session_state["current_chat_id"] not in st.session_state["chats"]
):
    st.session_state["current_chat_id"] = None
    st.query_params.pop("chat", None)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.title("🔍 MWI RAG Quest")
    st.caption("Hybrid Agentic Forensic Investigator")

    if st.button(
        "➕ New Chat",
        type="primary",
        use_container_width=True,
        help="Shortcut: Ctrl + Shift + O",
    ):
        start_blank_chat()
        st.rerun()

    st.divider()
    st.markdown("**Recent Chats**")

    sorted_chat_ids = sorted(
        st.session_state["chats"].keys(),
        key=lambda cid: st.session_state["chats"][cid].get("updated_at", ""),
        reverse=True,
    )

    if not sorted_chat_ids:
        st.caption("No saved investigations yet.")

    for cid in sorted_chat_ids:
        chat_data = st.session_state["chats"][cid]
        title = chat_data.get("title", "New Investigation")
        is_active = cid == st.session_state["current_chat_id"]

        col1, col2 = st.columns([5, 1])
        with col1:
            label = f"💬 {title}" if is_active else title
            if st.button(
                label,
                key=f"open_{cid}",
                type="secondary",
                use_container_width=True,
            ):
                st.session_state["current_chat_id"] = cid
                st.query_params["chat"] = cid
                st.rerun()

        with col2:
            if st.button("🗑️", key=f"del_{cid}", help="Delete chat"):
                del st.session_state["chats"][cid]
                if cid == st.session_state["current_chat_id"]:
                    st.session_state["current_chat_id"] = None
                    st.query_params.pop("chat", None)
                save_all_chats(st.session_state["chats"])
                st.rerun()

    st.divider()
    st.markdown("**Quick Test Questions**")

    for idx, question in enumerate(SAMPLE_QUESTIONS):
        if st.button(
            question[:58] + "...",
            key=f"sample_{idx}",
            use_container_width=True,
        ):
            st.session_state["pending_prompt"] = question
            st.rerun()


# --------------------------------------------------
# MAIN CHAT AREA
# --------------------------------------------------

st.title("MWI Enterprise Forensic Investigator")
st.caption(
    "Ask any multi-hop question across databases, policies, "
    "emails, Slack threads, and system logs. "
    "Press **Ctrl + Shift + O** anytime for a new chat."
)

if not os.getenv("GEMINI_API_KEY"):
    st.error("GEMINI_API_KEY is missing. Please add it to your `.env` file and restart.")
    st.stop()

try:
    agent = load_agent()
except Exception as exc:
    st.error(f"Agent initialization failed: {exc}")
    st.stop()


# --------------------------------------------------
# RENDER PREVIOUS MESSAGES (IF AN EXISTING CHAT IS OPEN)
# --------------------------------------------------

current_chat_id = st.session_state["current_chat_id"]
current_messages = (
    st.session_state["chats"][current_chat_id]["messages"]
    if current_chat_id is not None
    else []
)

for msg in current_messages:
    with st.chat_message(msg["role"]):
        if msg.get("steps"):
            with st.expander(
                f"View Investigation Trail ({len(msg['steps'])} steps)",
                expanded=False,
            ):
                for title, code_block, language in msg["steps"]:
                    st.markdown(title)
                    if code_block:
                        st.code(code_block, language=language)
        st.markdown(msg["content"])


# --------------------------------------------------
# HANDLE USER INPUT
# --------------------------------------------------

prompt = st.chat_input("Ask an investigation question...")

if not prompt and st.session_state.get("pending_prompt"):
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    prompt = prompt.strip()
    if not prompt:
        st.stop()

    # Only create a saved chat entry when the user actually sends a message
    if current_chat_id is None:
        current_chat_id = uuid.uuid4().hex[:8]
        st.session_state["chats"][current_chat_id] = {
            "title": "New Investigation",
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "messages": [],
        }
        st.session_state["current_chat_id"] = current_chat_id
        st.query_params["chat"] = current_chat_id

    current_chat = st.session_state["chats"][current_chat_id]
    is_first_message = len(current_chat["messages"]) == 0

    # Save user message
    current_chat["messages"].append({"role": "user", "content": prompt})
    current_chat["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    save_all_chats(st.session_state["chats"])

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        steps_log = []
        with st.status("Investigating across MWI data sources...", expanded=True) as status:
            def on_step(turn, fn_name, fn_args):
                title, code_block, language = format_step(turn, fn_name, fn_args)
                steps_log.append([title, code_block, language])
                st.markdown(title)
                if code_block:
                    st.code(code_block, language=language)

            try:
                answer = agent.ask(
                    prompt,
                    step_callback=on_step,
                    history=current_chat["messages"][:-1],
                )
                status.update(
                    label=f"Investigation complete ({len(steps_log)} steps)",
                    state="complete",
                    expanded=False,
                )
            except Exception as exc:
                status.update(label="Investigation failed", state="error", expanded=True)
                answer = f"**Investigation Error**\n\n`{type(exc).__name__}: {exc}`"

        st.markdown(answer)

    # Save assistant response
    current_chat["messages"].append(
        {
            "role": "assistant",
            "content": answer,
            "steps": steps_log,
        }
    )

    if is_first_message:
        current_chat["title"] = agent.generate_title(prompt, answer)

    current_chat["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    save_all_chats(st.session_state["chats"])
    st.rerun()