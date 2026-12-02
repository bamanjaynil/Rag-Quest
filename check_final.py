import json, csv
from pathlib import Path

def peek_json(path, count=2):
    print(f"\n=== {path} ===")
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
        if isinstance(data, list):
            print(f"Type: JSON list (len={len(data)})")
            for item in data[:count]:
                print(item)
        elif isinstance(data, dict):
            print(f"Type: JSON dict (keys={list(data.keys())})")
            for k in list(data.keys())[:count]:
                print(k, "->", data[k])
    except json.JSONDecodeError:
        print("Type: JSONL (line-delimited)")
        for i, line in enumerate(text.splitlines()[:count], 1):
            print(f"Line {i}: {line[:300]}")

for p in [
    "emails/emails.json",
    "slack/channels.json",
    "slack/users.json",
    "slack/messages.json",
    "logs/cloud_acl_audit.json",
]:
    peek_json(p)

for p in ["logs/payment_gateway.csv", "logs/gifting_events.csv"]:
    print(f"\n=== {p} ===")
    with open(p, encoding="utf-8") as f:
        reader = csv.reader(f)
        for i in range(3):
            print(next(reader, None))