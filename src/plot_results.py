from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

RES_DIR = Path("results")
CM_DIR = RES_DIR / "confusion_matrices"
CSV_PATH = RES_DIR / "benchmark_results.csv"

sns.set_theme(style="whitegrid", context="notebook")


def main():
    df = pd.read_csv(CSV_PATH)

    pivot = df.pivot(index="Backbone", columns="Classifier", values="Accuracy")
    pivot = pivot.reindex(index=["densenet121", "mobilenetv2", "resnet18"])
    plt.figure(figsize=(10, 4.5))
    sns.heatmap(
        pivot, annot=True, fmt=".2f", cmap="YlGnBu",
        cbar_kws={"label": "Accuracy (%)"}, linewidths=0.5
    )
    plt.title("Waste Classification Accuracy (%) — Backbone vs. Classifier (Clean Test Set)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RES_DIR / "accuracy_heatmap.png", dpi=200)
    plt.close()

    df_sorted = df.sort_values("F1_Score", ascending=True)
    plt.figure(figsize=(10, 7))
    colors = sns.color_palette("viridis", len(df_sorted))
    bars = plt.barh(df_sorted["Model"], df_sorted["F1_Score"], color=colors)
    plt.xlabel("F1-Score (%)")
    plt.title("All 15 Model Combinations Ranked by F1-Score", fontsize=12, fontweight="bold")
    plt.xlim(80, 95)
    for bar, val in zip(bars, df_sorted["F1_Score"]):
        plt.text(val + 0.15, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(RES_DIR / "f1_comparison.png", dpi=200)
    plt.close()

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=df, x="Recall", y="Precision",
        hue="Backbone", style="Classifier", s=160
    )
    plt.title("Precision vs. Recall Trade-off (Recyclable Class)", fontsize=12, fontweight="bold")
    plt.xlabel("Recall (%)")
    plt.ylabel("Precision (%)")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    plt.tight_layout()
    plt.savefig(RES_DIR / "precision_recall_tradeoff.png", dpi=200)
    plt.close()

    top = df.sort_values("Accuracy", ascending=False).iloc[0]
    cm_path = CM_DIR / f"{top['Backbone']}_{top['Classifier']}_cm.npy"
    cm = np.load(cm_path)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Organic (O)", "Recyclable (R)"],
        yticklabels=["Organic (O)", "Recyclable (R)"]
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"Best Model: {top['Model']}\nAcc: {top['Accuracy']}% | F1: {top['F1_Score']}%", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RES_DIR / "top_model_cm.png", dpi=200)
    plt.close()

    print("Saved 4 charts to results/:")
    for p in ["accuracy_heatmap.png", "f1_comparison.png", "precision_recall_tradeoff.png", "top_model_cm.png"]:
        print(f"  - results/{p}")


if __name__ == "__main__":
    main()