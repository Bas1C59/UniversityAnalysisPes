"""Saves the key figures as PNG files (reusing the visualization module)
so they can be placed in the PowerPoint and the PDF report."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "modules")
import data_loader as dl
import linear_algebra_pca as la
import visualization as viz

os.makedirs("figures", exist_ok=True)
_current = {"name": None}


def _save():
    plt.savefig(f"figures/{_current['name']}.png", dpi=130, bbox_inches="tight")
    plt.close()


plt.show = _save  # visualization functions call plt.show(); redirect it to a file save


def fig(name, func, *args, **kwargs):
    _current["name"] = name
    func(*args, **kwargs)


def build():
    raw = dl.load_combined({"Mathematics": "data/student-mat.csv",
                            "Portuguese": "data/student-por.csv"})
    df = dl.add_derived_columns(raw)

    fig("hist_g3", viz.plot_histogram, df, "G3", bins=21, title="Distribution of final grade (G3)")
    fig("count_subject", viz.plot_bar_counts, df, "subject", title="Records per subject")
    fig("box_subject", viz.plot_boxplot, df, "G3", by="subject", title="Final grade by subject")
    fig("box_failures", viz.plot_boxplot, df, "G3", by="failures", title="Final grade by past failures")
    fig("box_studytime", viz.plot_boxplot, df, "G3", by="studytime", title="Final grade by study time")
    fig("scatter_g2_g3", viz.plot_scatter, df, "G2", "G3", hue="result", title="G3 vs G2")
    fig("line_studytime", viz.plot_line_mean, df, "studytime", "G3", title="Mean G3 by study time")
    fig("stack_subject", viz.plot_stacked_bar, df, "subject", "result", title="Pass/Fail share by subject (%)")
    fig("stack_failures", viz.plot_stacked_bar, df, "failures", "result", title="Pass/Fail share by past failures (%)")
    fig("grouped_sex", viz.plot_grouped_bar, df, "subject", "sex", y="G3", title="Mean G3 by subject and sex")

    # trend over the three exams
    _current["name"] = "trend"
    means = df[["G1", "G2", "G3"]].mean()
    plt.figure(figsize=(6, 4))
    plt.plot(means.index, means.values, marker="o", color="purple")
    for x, y in zip(means.index, means.values):
        plt.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center")
    plt.title("Average grade across the three exams", fontweight="bold")
    plt.ylabel("Mean grade (0-20)")
    plt.show()

    cols = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime",
            "goout", "Dalc", "Walc", "health", "absences", "G1", "G2", "G3"]
    fig("corr", viz.plot_heatmap, df[cols].corr(), "Correlation heatmap")

    X = la.to_matrix(df, cols)
    R = la.correlation_matrix(X)
    vals, vecs = la.eigen_decomposition(R)
    ratio = la.explained_variance(vals)
    fig("scree", viz.plot_scree, ratio, title="Scree plot")
    scores = la.pca_scores(la.standardize(X), vecs, 2)
    fig("pca", viz.plot_pca_projection, scores, df["result"].values, title="2-D PCA projection")
    print("figures saved:", sorted(os.listdir("figures")))


if __name__ == "__main__":
    build()
