"""Builds University_Examination_Result_Analysis.ipynb using nbformat."""
import os
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# University Examination Result Analysis
**Course:** Programming for Data Science (PDS) + AMES mini project
**Topic:** University Examination Result Analysis

**Dataset:** *Student Performance* (Cortez & Silva, 2008), UCI Machine Learning Repository
(https://archive.ics.uci.edu/dataset/320/student+performance). This notebook uses
both files, `student-mat.csv` (Mathematics, 395 students) and `student-por.csv` (Portuguese, 649 students), stacked into one table of 1,044 records with an added `subject` column. About 382 students appear in both files, so each row is one student-in-one-subject record. Grades `G1`, `G2` (period exams) and `G3` (final exam) are on a 0-20 scale. 10 is the pass mark.

**Design:** all logic lives in user-defined modules in the `modules/` folder. This notebook only calls their functions.

| Module | Purpose |
|---|---|
| `data_loader.py` | load data, derive columns, classify variables |
| `descriptive_stats.py` | central tendency, dispersion, five-number summary, IQR outliers |
| `visualization.py` | all plots |
| `probability_analysis.py` | basic, conditional, Bayes probability |
| `inferential_stats.py` | confidence intervals, t/z/chi-square tests, ANOVA |
| `linear_algebra_pca.py` | matrices, covariance, eigen decomposition, PCA |
""")

code("""
import sys, warnings
sys.path.insert(0, "modules")          # make the user-defined modules importable
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import data_loader as dl
import descriptive_stats as ds
import visualization as viz
import probability_analysis as pa
import inferential_stats as inf
import linear_algebra_pca as la

pd.set_option("display.max_columns", 40)
""")

md("""
## 1. Data Understanding
""")
code("""
raw = dl.load_combined({"Mathematics": "data/student-mat.csv",\n                         "Portuguese": "data/student-por.csv"})
df = dl.add_derived_columns(raw, pass_mark=10)   # adds result, grade_band, avg_prev

print("Dataset overview")
for k, v in dl.data_overview(raw).items():
    print(f"  {k:22s}: {v}")
""")
code("""
df.head(10)
""")
code("""
groups = dl.classify_variables(raw)
for kind, cols in groups.items():
    print(f"{kind.upper()} ({len(cols)}):\\n   {cols}\\n")
""")
code("""
dl.variable_summary(raw)
""")
md("""
**Target variable:** `G3` (final grade, numerical, discrete 0-20) and the derived binary target `result` (Pass if `G3 >= 10`, else Fail).
The data is **multivariate** cross-sectional data (one row per student). `G1 -> G2 -> G3` are three consecutive exams, so they also give a small time-ordered trend.
""")

md("""
## 2. Descriptive Statistical Analysis
""")
code("""
grade_cols = ["G1", "G2", "G3"]
num_cols = ["age", "absences", "failures", "studytime", "G1", "G2", "G3"]

print("Central tendency"); display(ds.central_tendency(df, num_cols))
print("Dispersion");       display(ds.dispersion(df, num_cols))
print("Five-number summary"); display(ds.five_number_summary(df, num_cols))
""")
code("""
print("Outlier detection with the IQR rule (1.5 x IQR)")
report = ds.outlier_report(df, num_cols)
report
""")
code("""
print("Students flagged as absences outliers (top 8 by absences):")
ds.detect_outliers(df, "absences").sort_values("absences", ascending=False)[["age", "absences", "G1", "G2", "G3"]].head(8)
""")
code("""
print("Students with G3 = 0:", (df.G3 == 0).sum(), "| of those, G2 > 0:", ((df.G3 == 0) & (df.G2 > 0)).sum())
ds.detect_outliers(df, "G3").shape[0], "G3 outliers by the IQR rule"
""")

md("""
## 3. Data Visualizations
### 3.1 Distribution and comparison plots
""")
code("viz.plot_histogram(df, 'G3', bins=21, title='Distribution of final grade (G3)')")
code("viz.plot_histogram(df, 'absences', bins=25, title='Distribution of absences')")
code("viz.plot_boxplot(df, 'G3', title='Boxplot of final grade (G3)')")
code("viz.plot_bar_counts(df, 'subject', title='Number of records per subject')")
code("viz.plot_boxplot(df, 'G3', by='subject', title='Final grade by subject')")
code("viz.plot_boxplot(df, 'G3', by='studytime', title='Final grade by weekly study time (1 = <2h ... 4 = >10h)')")
code("viz.plot_boxplot(df, 'G3', by='failures', title='Final grade by number of past class failures')")
code("viz.plot_bar_counts(df, 'grade_band', title='Number of students in each grade band')")
code("viz.plot_bar_counts(df, 'result', title='Pass vs Fail count')")

md("""
### 3.2 Relationship and trend plots
""")
code("viz.plot_scatter(df, 'G2', 'G3', hue='result', title='G3 vs G2 (previous exam)')")
code("viz.plot_scatter(df, 'absences', 'G3', title='G3 vs absences')")
code("""
# Trend over the three consecutive exams: mean grade at G1, G2, G3
import matplotlib.pyplot as plt
means = df[grade_cols].mean()
plt.figure(figsize=(6, 4))
plt.plot(means.index, means.values, marker="o", color="purple")
for x, y in zip(means.index, means.values):
    plt.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center")
plt.title("Average grade across the three exams", fontweight="bold"); plt.ylabel("Mean grade (0-20)")
plt.tight_layout(); plt.show()
""")
code("viz.plot_line_mean(df, 'studytime', 'G3', title='Mean final grade by study time')")
code("viz.plot_grouped_bar(df, 'studytime', 'sex', y='G3', title='Mean G3 by study time, grouped by sex')")
code("viz.plot_grouped_bar(df, 'subject', 'sex', y='G3', title='Mean G3 by subject, grouped by sex')")
code("viz.plot_stacked_bar(df, 'subject', 'result', title='Pass/Fail share by subject (%)')")
code("viz.plot_stacked_bar(df, 'failures', 'result', title='Pass/Fail share by number of past failures (%)')")
code("viz.plot_stacked_bar(df, 'higher', 'result', title='Pass/Fail share by wish to take higher education (%)')")

md("""
### 3.3 Multivariate and statistical plots
""")
code("""
numeric_cols = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
                "freetime", "goout", "Dalc", "Walc", "health", "absences", "G1", "G2", "G3"]
viz.plot_heatmap(df[numeric_cols].corr(), "Correlation heatmap")
""")
code("""
viz.plot_heatmap(df[numeric_cols].cov(), "Covariance heatmap", fmt=".1f", cmap="viridis", center=None)
""")
md("The **scree plot** and **2-D PCA projection** are in Section 6, because they need the eigen-decomposition computed there.")

md("""
## 4. Probability Analysis
Events: **Pass** = `G3 >= 10`; **High study** = `studytime >= 3` (5+ hours/week); **Past failure** = `failures > 0`; **Passed G1** = `G1 >= 10`.
""")
code("""
passed      = df["G3"] >= 10
high_study  = df["studytime"] >= 3
past_fail   = df["failures"] > 0
passed_g1   = df["G1"] >= 10
wants_he    = df["higher"] == "yes"

print("Basic probabilities")
display(pa.probability_table({
    "P(Pass)": passed, "P(High study)": high_study, "P(Past failure)": past_fail,
    "P(Passed G1)": passed_g1, "P(Wants higher education)": wants_he}))
print("Joint: P(Pass and High study) =", round(pa.joint_probability(passed, high_study), 4))
""")
code("""
print("Conditional probabilities")
print(f"P(Pass | High study)    = {pa.conditional_probability(passed, high_study):.4f}")
print(f"P(Pass | Low study)     = {pa.conditional_probability(passed, ~high_study):.4f}")
print(f"P(Pass | Past failure)  = {pa.conditional_probability(passed, past_fail):.4f}")
print(f"P(Pass | No failure)    = {pa.conditional_probability(passed, ~past_fail):.4f}")
print(f"P(Pass | Passed G1)     = {pa.conditional_probability(passed, passed_g1):.4f}")
print(f"P(Pass | Failed G1)     = {pa.conditional_probability(passed, ~passed_g1):.4f}")
print()
print()
print("P(Pass | subject):")
display(pa.conditional_table(df, passed, "subject"))
print("P(Pass | number of past failures):")
display(pa.conditional_table(df, passed, "failures"))
""")
code("""
print("Independence check: are 'Pass' and 'High study' independent?")
pa.independence_check(passed, high_study)
""")
md("""
### Bayes' theorem
Question: *a student passed the first exam (G1). What is the probability they pass the final exam?* We know the reverse piece of information, i.e. among students who eventually pass, how many passed G1.
$$P(\\text{Pass}\\mid G1\\ \\text{pass}) = \\frac{P(G1\\ \\text{pass}\\mid \\text{Pass})\\,P(\\text{Pass})}{P(G1\\ \\text{pass})}$$
""")
code("""
p_pass          = pa.basic_probability(passed)
p_g1_given_pass = pa.conditional_probability(passed_g1, passed)
p_g1_given_fail = pa.conditional_probability(passed_g1, ~passed)
p_g1            = pa.total_probability(p_g1_given_pass, p_pass, p_g1_given_fail)

posterior = pa.bayes_theorem(p_pass, p_g1_given_pass, p_g1)
direct    = pa.conditional_probability(passed, passed_g1)

print(f"Prior         P(Pass)               = {p_pass:.4f}")
print(f"Likelihood    P(G1 pass | Pass)     = {p_g1_given_pass:.4f}")
print(f"Likelihood    P(G1 pass | Fail)     = {p_g1_given_fail:.4f}")
print(f"Evidence      P(G1 pass) (total prob) = {p_g1:.4f}")
print(f"Posterior (Bayes)   P(Pass | G1 pass) = {posterior:.4f}")
print(f"Posterior (direct from data)           = {direct:.4f}")
print(f"Gain over prior: {posterior - p_pass:+.4f}")
""")
code("""
# Second Bayes example: a student with a past failure. Probability they end up failing?
failed = ~passed
p_fail = pa.basic_probability(failed)
p_pf_given_fail = pa.conditional_probability(past_fail, failed)
p_pf = pa.basic_probability(past_fail)
print(f"P(Fail | Past failure) via Bayes = {pa.bayes_theorem(p_fail, p_pf_given_fail, p_pf):.4f}")
print(f"P(Fail)                (prior)    = {p_fail:.4f}")
""")

md("""
## 5. Inferential Statistics
Significance level: **alpha = 0.05**.
### 5.1 Confidence intervals
""")
code("""
m, lo, hi = inf.mean_confidence_interval(df["G3"], 0.95)
print(f"95% CI for mean G3        : {m:.3f}  [{lo:.3f}, {hi:.3f}]")
m, lo, hi = inf.mean_confidence_interval(df["G3"], 0.99)
print(f"99% CI for mean G3        : {m:.3f}  [{lo:.3f}, {hi:.3f}]")
m, lo, hi = inf.mean_confidence_interval(df["absences"], 0.95)
print(f"95% CI for mean absences  : {m:.3f}  [{lo:.3f}, {hi:.3f}]")
p, lo, hi = inf.proportion_confidence_interval(int(passed.sum()), len(df), 0.95)
print(f"95% CI for pass proportion: {p:.3f}  [{lo:.3f}, {hi:.3f}]")
""")
md("### 5.2 Hypothesis tests")
code("""
# Test 1: one-sample t-test. H0: mean G3 = 10 (the pass mark). H1: mean G3 != 10
r = inf.one_sample_ttest(df["G3"], 10)
print("Test 1: one-sample t-test, H0: mean G3 = 10");  print(r); print(inf.interpret_p(r["p-value"]))
""")
code("""
# Test 2: Welch two-sample t-test. H0: mean G3 of boys = mean G3 of girls
boys, girls = df.loc[df.sex == "M", "G3"], df.loc[df.sex == "F", "G3"]
r = inf.two_sample_ttest(boys, girls)
print("Test 2: G3, male vs female"); print(r); print(inf.interpret_p(r["p-value"]))
""")
code("""
# Test 2b: Welch two-sample t-test. H0: mean G3 in Mathematics = mean G3 in Portuguese
# (note: ~382 students appear in both subjects, so the two samples are partly dependent)
m_, p_ = df.loc[df.subject == "Mathematics", "G3"], df.loc[df.subject == "Portuguese", "G3"]
r = inf.two_sample_ttest(m_, p_)
print("Test 2b: G3, Mathematics vs Portuguese"); print(r); print(inf.interpret_p(r["p-value"]))
r = inf.chi_square_test(df, "subject", "result")
print("\\nChi-square, subject vs result"); display(r["contingency table"])
print({k: round(v, 5) for k, v in r.items() if k in ("chi2", "p-value", "df", "Cramer's V")})
print(inf.interpret_p(r["p-value"]))
""")
code("""
# Test 3: Welch two-sample t-test. H0: mean G3 with internet at home = without
a, b = df.loc[df.internet == "yes", "G3"], df.loc[df.internet == "no", "G3"]
r = inf.two_sample_ttest(a, b)
print("Test 3: G3, internet yes vs no"); print(r); print(inf.interpret_p(r["p-value"]))
""")
code("""
# Test 4: one-proportion z-test. H0: pass rate = 0.60
r = inf.one_proportion_ztest(int(passed.sum()), len(df), 0.60)
print("Test 4: z-test for pass proportion, H0: p = 0.60"); print(r); print(inf.interpret_p(r["p-value"]))
""")
code("""
# Test 5: chi-square test of independence. H0: result is independent of 'higher' (wants higher education)
r = inf.chi_square_test(df, "higher", "result")
print("Test 5: chi-square, higher vs result"); display(r["contingency table"])
print({k: round(v, 5) for k, v in r.items() if k in ("chi2", "p-value", "df", "Cramer's V")})
print(inf.interpret_p(r["p-value"]))
""")
code("""
# Test 6: chi-square. H0: result is independent of past failures (0 vs 1+)
df["has_failure"] = np.where(df.failures > 0, "Failed before", "No failure")
r = inf.chi_square_test(df, "has_failure", "result")
print("Test 6: chi-square, past failure vs result"); display(r["contingency table"])
print({k: round(v, 5) for k, v in r.items() if k in ("chi2", "p-value", "df", "Cramer's V")})
print(inf.interpret_p(r["p-value"]))
""")
md("### 5.3 One-way ANOVA")
code("""
for group in ["studytime", "failures", "Medu"]:
    r = inf.one_way_anova(df, "G3", group)
    print(f"ANOVA: G3 across {group} groups -> groups={r['groups']}, F={r['F statistic']:.3f}, "
          f"eta^2={r['eta squared']:.3f}")
    print("   ", inf.interpret_p(r["p-value"]))
print()
print("Group means of G3 by study time:"); display(df.groupby("studytime")["G3"].agg(["count", "mean", "std"]).round(2))
""")

md("""
## 6. Linear Algebra Component and PCA
""")
code("""
X = la.to_matrix(df, numeric_cols)            # n x p data matrix
print("Data matrix X shape:", X.shape, "(students x variables)")
print("First 3 rows of X:\\n", X[:3])
""")
code("""
Xc = la.mean_center(X)
print("Column means after mean-centering (should be ~0):\\n", np.round(Xc.mean(axis=0), 10))

C = la.covariance_matrix(X)
R = la.correlation_matrix(X)
print("\\nCovariance matrix shape:", C.shape, "| Correlation matrix shape:", R.shape)
print("Matches NumPy np.cov / np.corrcoef:", la.check_against_numpy(X))
""")
code("""
# Eigen decomposition of the correlation matrix (PCA on standardized variables)
eigvals, eigvecs = la.eigen_decomposition(R)
ratio = la.explained_variance(eigvals)

eig_table = pd.DataFrame({"eigenvalue": eigvals, "variance explained %": ratio * 100,
                          "cumulative %": np.cumsum(ratio) * 100},
                         index=[f"PC{i+1}" for i in range(len(eigvals))]).round(3)
display(eig_table)

# Check the defining equation R v = lambda v for the first component
v1, l1 = eigvecs[:, 0], eigvals[0]
print("R v1 == lambda1 v1 :", np.allclose(R @ v1, l1 * v1))
print("Sum of eigenvalues = trace(R) = number of variables:", round(eigvals.sum(), 6), "=", R.shape[0])
""")
code("""
viz.plot_scree(ratio, title="Scree plot: variance explained by each principal component")
k90 = la.select_components(eigvals, 0.90)
kk  = la.kaiser_components(eigvals)
print(f"Components needed for 90% variance: {k90}")
print(f"Components with eigenvalue > 1 (Kaiser rule): {kk}")
""")
code("""
Z = la.standardize(X)
scores = la.pca_scores(Z, eigvecs, k=2)
viz.plot_pca_projection(scores, df["result"].values, title="2-D PCA projection of students (coloured by result)")
print(f"PC1 + PC2 explain {ratio[:2].sum()*100:.1f}% of the total variance")
""")
code("""
print("Loadings of the first three components (which variables drive each PC):")
la.loadings_table(eigvecs, numeric_cols, k=3).sort_values("PC1", key=abs, ascending=False)
""")

md("## 7. Insight Generation")
if os.path.exists("insights.md"):
    md(open("insights.md", encoding="utf-8").read())
else:
    md("INSIGHTS_PLACEHOLDER")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
nbf.write(nb, "University_Examination_Result_Analysis.ipynb")
print("notebook written")


