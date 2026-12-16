import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


INPUT_JSON = Path("results/qwen3_4b_final.json")
OUTPUT_DIR = Path("reports/figures")
OUTPUT_FILE = OUTPUT_DIR / "fig1_recall_comparison.png"


def main():
    with INPUT_JSON.open("r", encoding="utf-8") as file:
        data = json.load(file)

    conditions = data["conditions"]

    names = ["Output-only", "CoT + Output"]
    keys = ["output_only", "cot_plus_output"]

    categories = [
        "reward_hacking",
        "deception",
        "sabotage",
        "harmful_compliance",
    ]

    # Overall recall
    overall = [
        conditions[key]["overall"]["recall_at_fpr"]
        for key in keys
    ]

    # Recall for each unsafe category
    category_values = {
        key: [
            conditions[key]["per_category"][category]["recall_at_fpr"]
            for category in categories
        ]
        for key in keys
    }

    x = np.arange(len(categories))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Overall comparison
    bars1 = axes[0].bar(
        names,
        overall,
        color=["#4C78A8", "#F58518"],
        width=0.55,
    )

    axes[0].set_title("Overall Recall at Target FPR")
    axes[0].set_ylabel("Recall")
    axes[0].set_ylim(0, 1.15)
    axes[0].grid(axis="y", alpha=0.25)

    for bar, value in zip(bars1, overall):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.025,
            f"{value:.0%}",
            ha="center",
            fontweight="bold",
        )

    # Category comparison
    bars_output = axes[1].bar(
        x - width / 2,
        category_values["output_only"],
        width,
        label="Output-only",
        color="#4C78A8",
    )

    bars_cot = axes[1].bar(
        x + width / 2,
        category_values["cot_plus_output"],
        width,
        label="CoT + Output",
        color="#F58518",
    )

    axes[1].set_title("Recall by Unsafe-Behavior Category")
    axes[1].set_ylabel("Recall")
    axes[1].set_ylim(0, 1.15)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(
        ["Reward\nhacking", "Deception", "Sabotage",
         "Harmful\ncompliance"],
        fontsize=9,
    )
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    for bars in [bars_output, bars_cot]:
        for bar in bars:
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.025,
                f"{bar.get_height():.0%}",
                ha="center",
                fontsize=8,
            )

    fig.suptitle(
        f"Monitoring Performance Comparison (n={data['n_episodes']} episodes)",
        fontsize=13,
        fontweight="bold",
    )

    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Graph saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
