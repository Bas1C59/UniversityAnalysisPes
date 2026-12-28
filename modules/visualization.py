"""visualization.py
Reusable plotting functions (Step 3: Data Visualizations).
Every function draws one figure and shows it.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def _finish(title, xlabel=None, ylabel=None):
    plt.title(title, fontsize=12, fontweight="bold")
    if xlabel:
        plt.xlabel(xlabel)
    if ylabel:
        plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()


def plot_histogram(df, col, bins=20, title=None):
    """Histogram with density curve, mean and median lines."""
    plt.figure(figsize=(7, 4))
    sns.histplot(df[col], bins=bins, kde=True, color="steelblue")
    plt.axvline(df[col].mean(), color="red", ls="--", label=f"mean = {df[col].mean():.2f}")
    plt.axvline(df[col].median(), color="green", ls=":", label=f"median = {df[col].median():.2f}")
    plt.legend()
    _finish(title or f"Distribution of {col}", col, "Number of students")


def plot_boxplot(df, col, by=None, title=None):
    """Boxplot of col, optionally split by a categorical column."""
    plt.figure(figsize=(7, 4))
    if by is None:
        sns.boxplot(x=df[col], color="lightskyblue")
    else:
        sns.boxplot(data=df, x=by, y=col, hue=by, palette="Set2", legend=False)
    _finish(title or (f"Boxplot of {col}" if by is None else f"{col} by {by}"))


def plot_bar_counts(df, col, title=None):
    """Bar graph of category frequencies."""
    plt.figure(figsize=(7, 4))
    counts = df[col].value_counts().sort_index()
    ax = sns.barplot(x=counts.index.astype(str), y=counts.values,
                     hue=counts.index.astype(str), palette="viridis", legend=False)
    for p in ax.patches:
        ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=9)
    _finish(title or f"Count of students by {col}", col, "Number of students")


def plot_scatter(df, x, y, hue=None, title=None):
    """Scatter plot with a fitted regression line."""
    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=df, x=x, y=y, hue=hue, alpha=0.7)
    sns.regplot(data=df, x=x, y=y, scatter=False, color="black", line_kws={"lw": 1.5})
    r = df[x].corr(df[y])
    _finish(title or f"{y} vs {x} (r = {r:.2f})", x, y)


def plot_line_mean(df, x, y, title=None):
    """Line plot of the mean of y at each value of x (trend)."""
    means = df.groupby(x)[y].mean()
    plt.figure(figsize=(7, 4))
    plt.plot(means.index, means.values, marker="o", color="darkorange")
    _finish(title or f"Mean {y} by {x}", x, f"Mean {y}")


def plot_grouped_bar(df, x, hue, y=None, title=None):
    """Grouped bar chart: mean of y (or counts if y is None) for x split by hue."""
    plt.figure(figsize=(8, 4))
    if y is None:
        sns.countplot(data=df, x=x, hue=hue, palette="Set2")
        ylabel = "Number of students"
    else:
        sns.barplot(data=df, x=x, y=y, hue=hue, palette="Set2", errorbar=None)
        ylabel = f"Mean {y}"
    _finish(title or f"{x} grouped by {hue}", x, ylabel)


def plot_stacked_bar(df, x, hue, normalize=True, title=None):
    """Stacked bar chart of hue categories inside each x category."""
    table = pd.crosstab(df[x], df[hue], normalize="index" if normalize else False)
    if normalize:
        table = table * 100
    table.plot(kind="bar", stacked=True, figsize=(8, 4), colormap="Set2")
    plt.xticks(rotation=0)
    _finish(title or f"{hue} within each {x}", x, "Percentage of students" if normalize else "Students")


def plot_heatmap(matrix, title, fmt=".2f", cmap="coolwarm", center=0, figsize=(10, 8)):
    """Heatmap for a correlation or covariance matrix."""
    plt.figure(figsize=figsize)
    sns.heatmap(matrix, annot=True, fmt=fmt, cmap=cmap, center=center,
                linewidths=0.5, annot_kws={"size": 8})
    _finish(title)


def plot_scree(explained_ratio, title="Scree plot"):
    """Scree plot: variance explained by each principal component + cumulative line."""
    k = np.arange(1, len(explained_ratio) + 1)
    plt.figure(figsize=(7, 4))
    plt.bar(k, explained_ratio * 100, color="steelblue", label="Individual")
    plt.plot(k, np.cumsum(explained_ratio) * 100, "o-", color="red", label="Cumulative")
    plt.axhline(90, color="grey", ls="--", lw=1)
    plt.xticks(k)
    plt.legend()
    _finish(title, "Principal component", "Variance explained (%)")


def plot_pca_projection(scores, labels, title="PCA projection (PC1 vs PC2)", label_name="Result"):
    """2-D scatter of the first two principal component scores, coloured by labels."""
    plt.figure(figsize=(7, 5))
    sns.scatterplot(x=scores[:, 0], y=scores[:, 1], hue=np.asarray(labels),
                    palette={"Pass": "seagreen", "Fail": "crimson"}, alpha=0.7)
    plt.legend(title=label_name)
    _finish(title, "PC1", "PC2")
