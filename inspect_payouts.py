import sqlite3
from pathlib import Path

DB_PATH = Path("database/mwi_enterprise.db")

if not DB_PATH.exists():
    raise FileNotFoundError(f"Database not found: {DB_PATH.resolve()}")

conn = sqlite3.connect(
    f"file:{DB_PATH.resolve().as_posix()}?mode=ro",
    uri=True
)
conn.row_factory = sqlite3.Row


def print_section(title):
    print("\n" + "=" * 85)
    print(title)
    print("=" * 85)


def run_query(title, sql):
    print_section(title)
    rows = conn.execute(sql).fetchall()
    if not rows:
        print("No records found.")
        return
    for row in rows:
        print(dict(row))


# 1. Foreign key integrity
print_section("FOREIGN KEY CHECK")
violations = conn.execute("PRAGMA foreign_key_check").fetchall()
print("Violations:", len(violations))
for violation in violations:
    print(tuple(violation))

# 2. Creator KYC status distribution
run_query(
    "CREATOR KYC DISTRIBUTION",
    """
    SELECT
        kyc_status,
        COUNT(*) AS creator_count
    FROM creators
    GROUP BY kyc_status
    ORDER BY creator_count DESC
    """
)

# 3. Payout status distribution
run_query(
    "PAYOUT STATUS DISTRIBUTION",
    """
    SELECT
        status,
        COUNT(*) AS payout_count,
        ROUND(SUM(net_inr), 2) AS total_net_inr
    FROM payouts
    GROUP BY status
    ORDER BY payout_count DESC
    """
)

# 4. Payout date range and monthly distribution
run_query(
    "PAYOUT MONTHLY DISTRIBUTION",
    """
    SELECT
        substr(paid_at, 1, 7) AS payment_month,
        status,
        COUNT(*) AS payout_count,
        ROUND(SUM(net_inr), 2) AS total_net_inr
    FROM payouts
    GROUP BY payment_month, status
    ORDER BY payment_month, status
    """
)

# 5. Highest-value payouts in the July-September period.
# This is an exploratory date filter, not yet a confirmed
# definition of the question's Q3 payout period.
run_query(
    "TOP Q3 CANDIDATE PAYOUTS",
    """
    SELECT
        p.payout_id,
        c.creator_id,
        c.handle,
        c.tier,
        c.kyc_status,
        p.gross_inr,
        p.platform_fee_inr,
        p.net_inr,
        p.status,
        p.paid_at,
        p.approved_by,
        e.name AS approver_name,
        e.role AS approver_role,
        e.department AS approver_department
    FROM payouts p
    JOIN creators c ON p.creator_id = c.creator_id
    LEFT JOIN employees e ON p.approved_by = e.emp_id
    WHERE p.paid_at >= '2026-07-01'
      AND p.paid_at < '2026-10-01'
    ORDER BY p.net_inr DESC
    LIMIT 20
    """
)

# 6. Paid payouts to creators whose KYC is NOT verified (PENDING or REJECTED)
run_query(
    "UNVERIFIED KYC PAID PAYOUTS",
    """
    SELECT
        p.payout_id,
        c.creator_id,
        c.handle,
        c.tier,
        c.kyc_status,
        c.watch_hours_q3,
        p.gross_inr,
        p.net_inr,
        p.status,
        p.paid_at,
        e.name AS approver_name,
        e.role AS approver_role
    FROM payouts p
    JOIN creators c ON p.creator_id = c.creator_id
    LEFT JOIN employees e ON p.approved_by = e.emp_id
    WHERE c.kyc_status != 'VERIFIED'
      AND p.status = 'PAID'
    ORDER BY p.net_inr DESC
    """
)

# 7. Check all fraud_overrides (often hides manual bypasses)
run_query(
    "FRAUD OVERRIDES LOG",
    """
    SELECT
        f.override_id,
        c.handle,
        c.kyc_status,
        e.name AS analyst_name,
        f.reason,
        f.created_at
    FROM fraud_overrides f
    JOIN creators c ON f.creator_id = c.creator_id
    JOIN employees e ON f.analyst_id = e.emp_id
    ORDER BY f.created_at DESC
    """
)

conn.close()
