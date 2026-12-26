"""Reconcile the published daily cash flows and paired scenario profits. No solver required."""
import csv
import math
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from statistics import fmean, median

PROJECTS = Path(__file__).resolve().parents[1] / "projects"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def indexed(rows, key, expected):
    counts = Counter(row[key] for row in rows)
    if set(counts) != expected or any(n != 1 for n in counts.values()):
        raise ValueError(f"Missing, extra or duplicate {key} in paired sample")
    return {row[key]: row for row in rows}


def check(x, y, name):
    if not (math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, rel_tol=0, abs_tol=1e-5)):
        raise ValueError(f"{name}: {x} vs {y}")


def microgrid():
    data = PROJECTS / "microgrid-2026/data"
    rows = read(data / "F06_q2_annual.csv")
    totals = {r["strategy"]: r for r in read(data / "strategy_summary.csv")}
    days = {(date(2025, 2, 1) + timedelta(days=i)).isoformat() for i in range(334)}
    cash = {}
    for label, key in [("S", "q2/S"), ("F-fast", "q2/F_fast")]:
        by_day = indexed([r for r in rows if r["strategy"] == label], "date", days)
        for day, r in by_day.items():
            check(float(r["plan_yuan"]) + float(r["emergency_yuan"]), float(r["cash_yuan"]), day)
        cash[label] = {day: float(r["cash_yuan"]) for day, r in by_day.items()}
        for col, total in [("cash_yuan", "total_cash_yuan"), ("plan_yuan", "plan_cost_yuan"),
                           ("emergency_yuan", "emergency_cost_yuan")]:
            check(math.fsum(float(r[col]) for r in by_day.values()), float(totals[key][total]), col)
        check(float(by_day[max(days)]["terminal_inventory_kwh"]),
              float(totals[key]["final_inventory_kwh"]), "terminal inventory")

    gaps = [cash["S"][d] - cash["F-fast"][d] for d in sorted(days)]
    saving = math.fsum(gaps)
    print(f"Microgrid | S minus F-fast | {saving:,.2f} CNY ({saving / math.fsum(cash['S'].values()):.2%})")
    print(f"Lower daily cost on {sum(d > 1e-6 for d in gaps)}/{len(gaps)} days, median {median(gaps):,.2f} CNY")
    print(f"Net saving excluding the 10 largest daily gains: {math.fsum(sorted(gaps)[:-10]):,.2f} CNY")
    return gaps


def agriculture():
    data = PROJECTS / "agriculture-2024/data"
    paired = indexed(read(data / "q3_common_paths_profits.csv"), "scenario", {str(i) for i in range(3000)})
    summary = {r["plan"]: r for r in read(data / "q3_common_paths_summary.csv")
               if r["surplus_rule"] == "half_price_surplus"
               and r["environment"] == "baseline_dependence_baseline_elasticity"}
    profits = {}
    for plan in ["q2_frozen", "q3_final"]:
        series = [float(r[f"{plan}_profit_yuan"]) for r in paired.values()]
        check(fmean(series), float(summary[plan]["mean_profit_yuan"]), plan)
        check(fmean(sorted(series)[:300]), float(summary[plan]["cvar_90_yuan"]), "lower tail")
        profits[plan] = series

    gaps = [a - b for a, b in zip(profits["q2_frozen"], profits["q3_final"])]
    print(f"Agriculture | Q2 minus Q3 | Q2 ahead on {sum(d > 0 for d in gaps)}/3000 paired paths")
    print(f"Mean profit difference {fmean(gaps):,.2f} CNY, median {median(gaps):,.2f} CNY")
    print(f"Mean of the lowest 10% of paired differences: {fmean(sorted(gaps)[:300]):,.2f} CNY")
    return gaps


if __name__ == "__main__":
    microgrid()
    agriculture()
