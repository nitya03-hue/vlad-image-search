import csv
import subprocess
from pathlib import Path
import matplotlib.pyplot as plt

OUT = Path("results/final")
OUT.mkdir(exist_ok=True)

with open(OUT / "vlad_k64_per_query.csv") as f:
    rows = list(csv.DictReader(f))

def improvement(row):
    return float(row["ap_rerank"]) - float(row["ap"])

examples = {
    "improved": max(rows, key=improvement),
    "failure": min(rows, key=improvement)
}

for name, row in examples.items():
    query = row["query_id"] + ".jpg"

    for stage, depth in [("before", 0), ("after", 20)]:
        subprocess.run([
            "./build/vlad_search", "search",
            "--images", "data/holidays/jpg",
            "--cache", "cache/final",
            "--vocab", "cache/final/vocab_k64.yml",
            "--query", query,
            "--rerank", str(depth),
            "--out", str(OUT / f"{name}_{stage}.jpg")
        ], check=True)

    fig, axes = plt.subplots(2, 1, figsize=(16, 7))

    axes[0].imshow(plt.imread(OUT / f"{name}_before.jpg"))
    axes[0].set_title(f"Before verification | AP: {float(row['ap']):.3f}")

    axes[1].imshow(plt.imread(OUT / f"{name}_after.jpg"))
    axes[1].set_title(f"After verification | AP: {float(row['ap_rerank']):.3f}")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(f"Query {query} — {name.title()} case")
    plt.tight_layout()
    plt.savefig(OUT / f"comparison_{name}.png", dpi=200)
    plt.close()

print("Comparison images saved.")