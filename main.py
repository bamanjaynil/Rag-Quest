import os
import sys

import config
import ingest
from agent import MWIAgent


def ensure_ready() -> None:
    if not os.getenv("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY not found. Add it to a .env file or set it in your environment.")
        sys.exit(1)

    if not (
        config.WORKING_DB_PATH.exists()
        and config.CHROMA_DIR.exists()
        and config.BM25_PATH.exists()
    ):
        print("Processed indexes not found. Running ingest.py automatically...")
        ingest.main()


def safe_ask(agent: MWIAgent, question: str):
    """Ask the agent; return (answer, None) on success or (None, error_message) on failure."""
    try:
        return agent.ask(question), None
    except Exception as exc:
        code = getattr(exc, "code", None)
        label = f" ({code})" if code else ""
        return None, (
            f"The Gemini API is busy or unavailable right now{label}. "
            f"Please try again in a minute.\nDetails: {exc}"
        )


def print_answer(answer: str) -> None:
    print("\n" + "=" * 75)
    print(answer)
    print("=" * 75)


def main() -> None:
    ensure_ready()
    agent = MWIAgent(verbose=True)

    # Support single-question CLI mode: python main.py "Your question here"
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(f"\nQuestion: {question}\n")
        answer, error = safe_ask(agent, question)
        if error:
            print(f"\nERROR: {error}")
            sys.exit(1)
        print_answer(answer)
        return

    # Interactive mode
    print("\nMWI Enterprise RAG Investigator Ready. Type 'exit' to quit.")
    while True:
        try:
            question = input("\nAsk a question > ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break

        print()
        answer, error = safe_ask(agent, question)
        if error:
            print(f"\nERROR: {error}")
            continue
        print_answer(answer)


if __name__ == "__main__":
    main()
