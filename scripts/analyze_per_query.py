"""Per-query analysis of geometric re-ranking.

Reads the per-query CSV written by `vlad_search evaluate --csv` and checks how
re-ranking changed each query: how many queries improved, got worse or stayed
the same, how the gain depends on the number of correct images, and which
queries changed the most.

Usage (from the project folder):
    python3 scripts/analyze_per_query.py [per_query.csv] [output folder]
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

CSV_PATH = Path(sys.argv[1] if len(sys.argv) > 1 else "results/final/vlad_k64_per_query.csv")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "results/final")
EPS = 1e-6  # changes smaller than this count as "no change"

rows = []
with open(CSV_PATH) as f:
    for r in csv.DictReader(f):
        rows.append({
            "query": r["query_id"],
            "relevant": int(r["num_relevant"]),
            "ap": float(r["ap"]),
            "ap_rerank": float(r["ap_rerank"]),
            "p5": float(r["p5"]),
            "p5_rerank": float(r["p5_rerank"]),
        })

n = len(rows)
for r in rows:
    r["gain"] = r["ap_rerank"] - r["ap"]

improved = [r for r in rows if r["gain"] > EPS]
worse = [r for r in rows if r["gain"] < -EPS]
same = [r for r in rows if abs(r["gain"]) <= EPS]
perfect_before = sum(1 for r in rows if r["ap"] >= 1 - EPS)
perfect_after = sum(1 for r in rows if r["ap_rerank"] >= 1 - EPS)

mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
map_before = mean([r["ap"] for r in rows])
map_after = mean([r["ap_rerank"] for r in rows])

# Group queries by how many correct images they have.
def group(k):
    return str(k) if k <= 3 else "4+"

groups = defaultdict(list)
for r in rows:
    groups[group(r["relevant"])].append(r)

lines = []
lines.append("# Per-query analysis of geometric re-ranking\n")
lines.append(f"Source: `{CSV_PATH}` ({n} queries)\n")
lines.append("## Overall\n")
lines.append("| | Value |")
lines.append("|---|---:|")
lines.append(f"| mAP before re-ranking | {map_before:.4f} |")
lines.append(f"| mAP after re-ranking | {map_after:.4f} |")
lines.append(f"| Queries improved | {len(improved)} ({100 * len(improved) / n:.1f}%) |")
lines.append(f"| Queries unchanged | {len(same)} ({100 * len(same) / n:.1f}%) |")
lines.append(f"| Queries worse | {len(worse)} ({100 * len(worse) / n:.1f}%) |")
lines.append(f"| Average AP gain of improved queries | {mean([r['gain'] for r in improved]):+.4f} |")
lines.append(f"| Average AP loss of worse queries | {mean([r['gain'] for r in worse]):+.4f} |")
lines.append(f"| Queries with perfect AP (1.0) before / after | {perfect_before} / {perfect_after} |")
lines.append("")

lines.append("## By number of correct images per query\n")
lines.append("| Correct images | Queries | mAP before | mAP after | Gain | Improved | Worse |")
lines.append("|---|---:|---:|---:|---:|---:|---:|")
for key in ["1", "2", "3", "4+"]:
    g = groups.get(key, [])
    if not g:
        continue
    b, a = mean([r["ap"] for r in g]), mean([r["ap_rerank"] for r in g])
    up = sum(1 for r in g if r["gain"] > EPS)
    down = sum(1 for r in g if r["gain"] < -EPS)
    lines.append(f"| {key} | {len(g)} | {b:.4f} | {a:.4f} | {a - b:+.4f} | {up} | {down} |")
lines.append("")

def table(title, items):
    lines.append(f"## {title}\n")
    lines.append("| Query | Correct images | AP before | AP after | Change |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in items:
        lines.append(f"| {r['query']}.jpg | {r['relevant']} | {r['ap']:.3f} | {r['ap_rerank']:.3f} | {r['gain']:+.3f} |")
    lines.append("")

table("10 most improved queries", sorted(improved, key=lambda r: -r["gain"])[:10])
table("10 queries that got worse", sorted(worse, key=lambda r: r["gain"])[:10])

OUT.mkdir(parents=True, exist_ok=True)
report = OUT / "per_query_analysis.md"
report.write_text("\n".join(lines))
print("\n".join(lines))
print(f"Saved {report}")

# Histogram of AP changes (skipped if matplotlib is not installed).
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not found, skipping the histogram")
    sys.exit(0)

changed = [r["gain"] for r in rows if abs(r["gain"]) > EPS]
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(changed, bins=30, color="#2a7f8f", edgecolor="white")
ax.axvline(0, color="black", linewidth=1)
ax.set_xlabel("Change in AP after re-ranking")
ax.set_ylabel("Number of queries")
ax.set_title(f"AP change per query ({len(improved)} improved, {len(worse)} worse, "
             f"{len(same)} unchanged not shown)")
fig.tight_layout()
plot = OUT / "per_query_ap_change.png"
fig.savefig(plot, dpi=150)
print(f"Saved {plot}")
