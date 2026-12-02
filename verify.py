import re
import time
from pathlib import Path

from agent import MWIAgent
from main import ensure_ready

TEST_QUESTIONS = [
    (
        "Q1_Onboarding_Payout",
        "Which creator received a major Q3 payout despite failing mandatory onboarding requirements? How much was paid, and who approved it?",
        ["[SQL:", "[EMAIL:"],
    ),
    (
        "Q2_Cloud_Exposure",
        "Which cloud storage bucket caused the PII and SDK exposure? What files were inside it, and which security standard did it violate?",
        ["[LOG:", "[DOC:"],
    ),
    (
        "Q3_HDFC_Fraud_Alert",
        "What happened in the HDFC fraud alert on November 17? Which creator and transactions were involved, and was there a fraud override?",
        ["[SQL:", "[DOC:"],
    ),
    (
        "Q4_Incident_SLA",
        "Which security or operational incidents breached the notification SLA defined in the Data Breach Response Playbook? List exact detection and notification timestamps.",
        ["[SQL:", "[DOC:"],
    ),
    (
        "Q5_Privilege_And_Auth_Logs",
        "Are there any employees whose workstation IP appears in auth_access.log performing unauthorized or suspicious actions, or using revoked permissions?",
        ["[SQL:", "[LOG:"],
    ),
    (
        "Q6_DMCA_Compliance",
        "Which creator received a DMCA notice from Apex Audio, and did MWI follow every step of its DMCA SOP? Check Slack and moderation logs for any discrepancies.",
        ["[SQL:", "[DOC:"],
    ),
]


def run_suite() -> None:
    ensure_ready()
    agent = MWIAgent(verbose=True)

    report_lines = ["# MWI RAG Verification Report\n"]
    passed = 0

    for label, question, expected_tags in TEST_QUESTIONS:
        print("\n" + "=" * 80)
        print(f"RUNNING {label}")
        print(f"Q: {question}")
        print("=" * 80)

        start = time.time()
        try:
            answer = agent.ask(question)
        except Exception as exc:
            answer = f"ERROR: {exc}"
        elapsed = time.time() - start

        missing_tags = [tag for tag in expected_tags if tag not in answer]
        all_citations = re.findall(r"\[(?:DOC|SQL|LOG|EMAIL|SLACK):[^\]]+\]", answer)

        status = "PASS" if (not missing_tags and "ERROR:" not in answer and "Reached maximum" not in answer) else "NEEDS REVIEW"
        if status == "PASS":
            passed += 1

        print(f"\n-> Status: {status} | Time: {elapsed:.1f}s | Citations found: {len(all_citations)}")
        if missing_tags:
            print(f"-> Missing expected citation types: {missing_tags}")

        report_lines.append(f"## {label} — {status} ({elapsed:.1f}s)\n")
        report_lines.append(f"**Question:** {question}\n")
        report_lines.append(f"**Citations Detected ({len(all_citations)}):** {', '.join(sorted(set(all_citations))) or 'None'}\n")
        if missing_tags:
            report_lines.append(f"**Missing Expected Tags:** {missing_tags}\n")
        report_lines.append(f"\n{answer}\n\n---\n")

        # Brief pause to stay comfortably under free-tier RPM limits
        time.sleep(2)

    out_path = Path("test_report.md")
    out_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("\n" + "=" * 80)
    print(f"SUITE COMPLETE: {passed}/{len(TEST_QUESTIONS)} PASSED")
    print(f"Full answers saved to: {out_path.resolve()}")
    print("=" * 80)


if __name__ == "__main__":
    run_suite()