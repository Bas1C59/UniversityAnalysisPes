"""inferential_stats.py
Confidence intervals, hypothesis tests and ANOVA (Step 5: Inferential Statistics).
"""
import numpy as np
import pandas as pd
from scipy import stats


def mean_confidence_interval(x, confidence=0.95):
    """t-based confidence interval for a population mean. Returns (mean, low, high)."""
    x = np.asarray(x, dtype=float)
    n, mean, se = len(x), x.mean(), stats.sem(x)
    margin = stats.t.ppf((1 + confidence) / 2, df=n - 1) * se
    return mean, mean - margin, mean + margin


def proportion_confidence_interval(successes, n, confidence=0.95):
    """Normal-approximation confidence interval for a proportion. Returns (p, low, high)."""
    p = successes / n
    z = stats.norm.ppf((1 + confidence) / 2)
    margin = z * np.sqrt(p * (1 - p) / n)
    return p, max(0, p - margin), min(1, p + margin)


def one_sample_ttest(x, popmean):
    """H0: population mean = popmean. Returns dict with t, p-value, df."""
    t, p = stats.ttest_1samp(x, popmean)
    return {"t statistic": t, "p-value": p, "df": len(x) - 1}


def two_sample_ttest(a, b):
    """Welch's t-test (unequal variances) with Cohen's d effect size."""
    t, p = stats.ttest_ind(a, b, equal_var=False)
    pooled_sd = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    d = (np.mean(a) - np.mean(b)) / pooled_sd
    return {"mean A": np.mean(a), "mean B": np.mean(b), "t statistic": t,
            "p-value": p, "Cohen's d": d}


def one_proportion_ztest(successes, n, p0):
    """H0: population proportion = p0 (two-sided z-test)."""
    p_hat = successes / n
    z = (p_hat - p0) / np.sqrt(p0 * (1 - p0) / n)
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    return {"sample proportion": p_hat, "z statistic": z, "p-value": p_value}


def chi_square_test(df, col_a, col_b):
    """Chi-square test of independence with Cramer's V effect size."""
    table = pd.crosstab(df[col_a], df[col_b])
    chi2, p, dof, expected = stats.chi2_contingency(table)
    n = table.values.sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return {"contingency table": table, "chi2": chi2, "p-value": p,
            "df": dof, "Cramer's V": v, "expected": pd.DataFrame(expected, index=table.index, columns=table.columns)}


def one_way_anova(df, value_col, group_col):
    """One-way ANOVA with eta-squared effect size."""
    groups = [g[value_col].values for _, g in df.groupby(group_col)]
    f, p = stats.f_oneway(*groups)
    grand = df[value_col].mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_total = ((df[value_col] - grand) ** 2).sum()
    return {"groups": len(groups), "F statistic": f, "p-value": p,
            "eta squared": ss_between / ss_total}


def interpret_p(p, alpha=0.05):
    """Plain-language decision for a p-value."""
    if p < alpha:
        return f"p = {p:.4g} < {alpha}: reject H0 (statistically significant)."
    return f"p = {p:.4g} >= {alpha}: fail to reject H0 (not significant)."
