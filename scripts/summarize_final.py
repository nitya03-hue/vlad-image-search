from pathlib import Path
import re
import csv
import matplotlib.pyplot as plt

OUT = Path("results/final")

experiments = [
    ("BoW K=64", "bow_k64", False),
    ("BoW K=1000", "bow_k1000", False),
    ("VLAD K=16", "vlad_k16", False),
    ("VLAD K=32", "vlad_k32", False),
    ("VLAD K=64", "vlad_k64_rerank20", False),
    ("VLAD K=128", "vlad_k128", False),
    ("VLAD K=256", "vlad_k256", False),
    ("No power norm", "vlad_no_power", False),
    ("Intra-normalization", "vlad_intra", False),
    ("RootSIFT", "rootsift_rerank20", False),
    ("Homography Top 20", "vlad_k64_rerank20", True),
    ("RootSIFT Top 20", "rootsift_rerank20", True),
    ("Fundamental Top 20", "fundamental_rerank20", True),
    ("Ratio score Top 20", "ratio_score_rerank20", True),
    ("Homography Top 5", "vlad_rerank5", True),
    ("Homography Top 10", "vlad_rerank10", True),
    ("Homography Top 50", "vlad_rerank50", True),
]

rows = []

for label, filename, reranked in experiments:
    text = (OUT / f"{filename}.txt").read_text()

    maps = re.findall(r"mAP:\s+([\d.]+)", text)
    p5s = re.findall(r"precision@5:\s+([\d.]+)", text)
    times = re.findall(r"re-rank time:\s+([\d.]+)", text)

    index = 1 if reranked else 0

    rows.append([
        label,
        float(maps[index]),
        float(p5s[index]),
        float(times[0]) if reranked else 0
    ])

# Save CSV table.
with open(OUT / "summary.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow(["Method", "mAP", "Precision@5", "Rerank time (ms)"])
    writer.writerows(rows)

# Save Markdown table.
with open(OUT / "summary.md", "w") as f:
    f.write("| Method | mAP | Precision@5 | Rerank time (ms) |\n")
    f.write("|---|---:|---:|---:|\n")

    for name, ap, p5, time in rows:
        f.write(f"| {name} | {ap:.4f} | {p5:.4f} | {time:.2f} |\n")

# Chart 1: Vocabulary size.
plt.figure(figsize=(8, 5))
plt.plot([16, 32, 64, 128, 256],
         [r[1] for r in rows[2:7]],
         marker="o", color="steelblue")
plt.xscale("log", base=2)
plt.xticks([16, 32, 64, 128, 256],
           [16, 32, 64, 128, 256])
plt.xlabel("Vocabulary Size (K)")
plt.ylabel("mAP")
plt.title("VLAD Vocabulary Size vs Retrieval Accuracy")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "vocabulary_comparison.png", dpi=300)
plt.close()

# Chart 2: Method comparison.
selected = [rows[i] for i in [0, 1, 4, 10, 11, 12, 13]]

plt.figure(figsize=(10, 6))
plt.barh([r[0] for r in selected],
         [r[1] * 100 for r in selected],
         color="steelblue")
plt.xlabel("mAP (%)")
plt.title("Image Retrieval Method Comparison")
plt.xlim(0, 100)
plt.tight_layout()
plt.savefig(OUT / "method_comparison.png", dpi=300)
plt.close()

# Chart 3: Re-ranking accuracy and computation time.
depths = [0, 5, 10, 20, 50]
selected = [rows[i] for i in [4, 14, 15, 10, 16]]

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

axes[0].plot(depths, [r[1] * 100 for r in selected],
             marker="o", color="steelblue")
axes[0].set_xlabel("Shortlist Size")
axes[0].set_ylabel("mAP (%)")
axes[0].set_title("Retrieval Accuracy")

axes[1].plot(depths, [r[3] for r in selected],
             marker="o", color="darkorange")
axes[1].set_xlabel("Shortlist Size")
axes[1].set_ylabel("Re-ranking Time (ms)")
axes[1].set_title("Computational Cost")

plt.tight_layout()
plt.savefig(OUT / "reranking_tradeoff.png", dpi=300)
plt.close()

print("Summary and all three graphs saved.")