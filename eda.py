"""
eda.py
------
Quick exploratory data analysis utilities.
I run this once at the start of any new fraud dataset to understand
class imbalance, feature distributions, and obvious correlations.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})


def class_distribution(df: pd.DataFrame, target: str = "Class"):
    counts = df[target].value_counts()
    labels = ["Legitimate", "Fraudulent"]
    colors = ["#3A86FF", "#FF006E"]

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, counts.values, color=colors, width=0.5, edgecolor="white")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 200,
                f"{val:,}", ha="center", fontsize=10)
    ax.set_title(f"Class Distribution  (fraud rate = {counts[1]/counts.sum():.3%})")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig("reports/class_distribution.png")
    plt.show()
    print(counts)


def amount_distribution(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for label, grp in df.groupby("Class"):
        name = "Fraud" if label == 1 else "Legit"
        axes[0].hist(grp["Amount"], bins=80, alpha=0.6, label=name, density=True)
        axes[1].hist(np.log1p(grp["Amount"]), bins=80, alpha=0.6, label=name, density=True)

    axes[0].set(title="Transaction Amount", xlabel="Amount ($)")
    axes[1].set(title="log1p(Amount)", xlabel="log Amount")
    for ax in axes:
        ax.legend()
    plt.tight_layout()
    plt.savefig("reports/amount_distribution.png")
    plt.show()


def ks_feature_importance(df: pd.DataFrame, target: str = "Class") -> pd.DataFrame:
    """
    Kolmogorov-Smirnov test between fraud / legit distributions for each feature.
    High KS statistic = feature shifts a lot between classes = potentially useful.
    This is a quick-and-dirty filter before feeding features to the model.
    """
    fraud = df[df[target] == 1]
    legit = df[df[target] == 0]
    features = [c for c in df.columns if c != target]

    records = []
    for feat in features:
        stat, pval = ks_2samp(fraud[feat].dropna(), legit[feat].dropna())
        records.append({"feature": feat, "ks_stat": round(stat, 4), "p_value": round(pval, 6)})

    result = pd.DataFrame(records).sort_values("ks_stat", ascending=False)
    print("\nTop 10 features by KS statistic:")
    print(result.head(10).to_string(index=False))
    return result


def correlation_heatmap(df: pd.DataFrame, n_features: int = 15):
    """Correlation of top N features with the target."""
    target_corr = df.corr()["Class"].abs().sort_values(ascending=False)
    top_feats   = target_corr.index[1 : n_features + 1].tolist() + ["Class"]
    sub         = df[top_feats].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(sub, dtype=bool))
    sns.heatmap(sub, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, linewidths=0.4, annot_kws={"size": 8})
    ax.set_title(f"Correlation Heatmap — Top {n_features} Features")
    plt.tight_layout()
    plt.savefig("reports/correlation_heatmap.png")
    plt.show()


if __name__ == "__main__":
    df = pd.read_csv("data/creditcard.csv")
    class_distribution(df)
    amount_distribution(df)
    ks_feature_importance(df)
    correlation_heatmap(df)
