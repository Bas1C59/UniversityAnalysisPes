# Code Explanation: University Examination Result Analysis

This file explains every part of the project: the dataset, the folder layout, each module and function, each notebook section, and how to read the results.

---

## 1. Project overview

| Item | Detail |
|---|---|
| Topic | University Examination Result Analysis |
| Dataset | *Student Performance* (Cortez & Silva, 2008), UCI Machine Learning Repository, both files, `student-mat.csv` (Mathematics) and `student-por.csv` (Portuguese), stacked into one table |
| Source | https://archive.ics.uci.edu/dataset/320/student+performance |
| Size | 1,044 records (395 Mathematics + 649 Portuguese), 33 original variables + `subject`, no missing values. About 382 students appear in both files. |
| Target | `G3` (final exam grade, 0-20) and derived `result` (Pass if G3 >= 10, else Fail) |
| Notebook | `University_Examination_Result_Analysis.ipynb` |

**Why this dataset:** it is public, has real exam grades for three consecutive exams (G1, G2, G3), and has numerical, ordinal and nominal variables. That lets every mandatory step in the guidelines (descriptive statistics, probability, hypothesis tests, ANOVA, PCA) be done on real data. The Portuguese schools are secondary schools, so the study is a stand-in for university results. The same code works on any exam dataset with the same columns. Both subject files are used so the study also compares a harder subject (Mathematics) with an easier one (Portuguese).

### Folder layout

```
assignment/
|-- University_Examination_Result_Analysis.ipynb   main notebook (already executed, outputs saved)
|-- EXPLANATION.md                                  this file
|-- build_notebook.py                               script that generated the notebook
|-- insights.md                                     text of the "Insight Generation" section
|-- data/
|   |-- student-mat.csv                             Mathematics records (semicolon-separated)
|   |-- student-por.csv                             Portuguese records
|   |-- dataset_description.txt                     original column descriptions from UCI
|-- modules/                                        user-defined modules
    |-- data_loader.py
    |-- descriptive_stats.py
    |-- visualization.py
    |-- probability_analysis.py
    |-- inferential_stats.py
    |-- linear_algebra_pca.py
```

### How the guidelines are met

| Guideline | Where |
|---|---|
| 1 Data understanding | Notebook section 1, `data_loader.py` |
| 2 Descriptive statistics | Section 2, `descriptive_stats.py` |
| 3 Visualizations | Section 3, `visualization.py` (scree plot and PCA plot in section 6) |
| 4 Probability and Bayes | Section 4, `probability_analysis.py` |
| 5 Inferential statistics | Section 5, `inferential_stats.py` |
| 6 Linear algebra and PCA | Section 6, `linear_algebra_pca.py` |
| 7 Insights | Section 7 |
| 8 Report format | The notebook is the report: description and source at the top, then sections 1 to 7 |
| PDS: user-defined functions | Every module contains small functions, each with one job, parameters and a return value |
| PDS: user-defined modules | Six modules, grouped by task, imported by the notebook |
| PDS: modular design | The notebook contains no analysis logic. It only calls module functions and prints or plots the results |

### How to run

```
pip install pandas numpy matplotlib seaborn scipy jupyter
jupyter notebook University_Examination_Result_Analysis.ipynb
```
Run the cells from top to bottom. The first code cell adds `modules/` to `sys.path`, so run Jupyter from the `assignment` folder.

---

## 2. Dataset columns

| Group | Columns |
|---|---|
| Student info | `school`, `sex`, `age`, `address` (urban/rural), `famsize`, `Pstatus` (parents together/apart) |
| Family | `Medu`, `Fedu` (parents' education 0-4), `Mjob`, `Fjob`, `guardian`, `famrel` (family relationship 1-5) |
| Study habits | `studytime` (1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h weekly), `failures` (past class failures), `schoolsup`, `famsup`, `paid` (extra paid classes), `activities`, `higher` (wants higher education) |
| Lifestyle | `traveltime`, `freetime`, `goout`, `Dalc` and `Walc` (weekday and weekend alcohol), `health`, `romantic`, `internet`, `nursery`, `reason` |
| Attendance | `absences` (number of school absences) |
| Added by code | `subject` (Mathematics or Portuguese), tagged when the two files are stacked |
| Grades | `G1`, `G2` (period exams), `G3` (final exam), all on a 0-20 scale |

Columns added by the code: `result` (Pass/Fail), `grade_band` (five labelled bands), `avg_prev` (mean of G1 and G2), and in the notebook `has_failure` (failed before / no failure).

---

## 3. Module-by-module explanation

### 3.1 `data_loader.py`

| Function | What it does | Why |
|---|---|---|
| `load_combined(paths_by_subject, sep)` | Loads each file with `load_dataset`, adds a `subject` column, and stacks them with `pd.concat`. | Lets the analysis use both subjects at once and compare them. |
| `load_dataset(path, sep=";")` | Reads the CSV with `pd.read_csv`. Converts `G1`, `G2`, `G3` with `pd.to_numeric`. | The file uses `;` as separator and stores G1/G2 as quoted text. Conversion guarantees numbers. |
| `add_derived_columns(df, pass_mark=10)` | Returns a copy with `result`, `grade_band` (using `pd.cut` on fixed bins) and `avg_prev`. | The analysis needs a binary outcome for probability, chi-square and PCA colouring. Working on a copy avoids changing the original data. |
| `classify_variables(df, ordinal_cols, discrete_max_unique)` | Loops over columns and sorts them into discrete numerical, continuous numerical, ordinal categorical and nominal categorical. | Implements "identify data type". Ordinal columns are given in the constant `ORDINAL_COLUMNS`. Numeric columns with whole-number values and at most 30 unique values count as discrete. Text columns are nominal. |
| `data_overview(df)` | Dictionary with row count, column count, missing values, duplicate rows, numeric and non-numeric column counts. | Quick data-quality check. |
| `variable_summary(df)` | Table of dtype, number of unique values, and example for every column. | Shows the structure at a glance. |

Result: 1,044 rows, 34 columns, 0 missing, 0 duplicates. `absences` is the only column with more than 30 unique values (35), so it is the only one labelled continuous, although it is really a count. This is a limit of the simple rule. The notebook text calls the grades discrete.

### 3.2 `descriptive_stats.py`

| Function | Explanation |
|---|---|
| `central_tendency(df, cols)` | Mean, median and mode. Mean is the average, the median is the middle value (robust to extremes), the mode is the most frequent value. A mean far from the median signals skew (e.g. absences: mean 5.7, median 4). |
| `dispersion(df, cols)` | Variance (average squared distance from the mean), standard deviation (its square root, in original units), range (max - min) and IQR (Q3 - Q1, the spread of the middle 50%). Uses the sample formulas (divide by n - 1). |
| `five_number_summary(df, cols)` | Min, Q1 (25th percentile), median, Q3 (75th percentile), max. This is the data behind a boxplot. |
| `iqr_bounds(series, k=1.5)` | Returns Q1, Q3, IQR, and the lower and upper fences `Q1 - 1.5 IQR` and `Q3 + 1.5 IQR`. |
| `detect_outliers(df, col, k)` | Returns the rows whose value lies outside the fences. |
| `outlier_report(df, cols, k)` | Builds one table of fences and the count and percentage of outliers per column. |

Interpretation points:
- `G3`: mean 11.34, median 11, standard deviation 3.86. The distribution is slightly left-skewed because of the zero grades.
- `absences`: 54 outliers (5.2%), maximum 75. These are real values, not errors, so they are kept.
- `failures`: 183 "outliers", because Q1 = Q3 = 0 and the IQR is 0, so any non-zero value is flagged. The IQR rule is not meaningful for this very discrete variable.
- `G3`: the IQR rule flags 54 records, almost all of them the 53 students with G3 = 0 (38 in Mathematics, 15 in Portuguese). In Mathematics alone the lower fence was -1, so the zeros were invisible. In the combined data it is 4. The notebook also counts the zeros separately.

### 3.3 `visualization.py`

All functions create one figure with Matplotlib/Seaborn and call `plt.show()`. A shared helper `_finish(title, xlabel, ylabel)` sets the title and labels and calls `tight_layout`, which avoids repeating those lines in each function.

| Function | Plot | Use in notebook |
|---|---|---|
| `plot_histogram(df, col, bins, title)` | Histogram with density curve (KDE) and mean and median lines | Shape of G3 and absences |
| `plot_boxplot(df, col, by, title)` | Boxplot of one variable, or one box per category when `by` is given | G3 overall, by study time, by failures |
| `plot_bar_counts(df, col, title)` | Bar graph of category frequencies with labels | Grade bands, Pass/Fail, records per subject |
| `plot_scatter(df, x, y, hue, title)` | Scatter plot plus regression line, correlation r in the title | G3 vs G2, G3 vs absences |
| `plot_line_mean(df, x, y, title)` | Line plot of the mean of y at each x | Mean G3 by study time |
| `plot_grouped_bar(df, x, hue, y, title)` | Grouped bars (side by side) of mean y, or counts if y is None | Mean G3 by study time and sex |
| `plot_stacked_bar(df, x, hue, normalize, title)` | Stacked bars. With `normalize=True` each bar is 100%, so shares can be compared across groups of different size | Pass/Fail share by failures and by `higher` |
| `plot_heatmap(matrix, title, fmt, cmap, center, figsize)` | Annotated heatmap for any square matrix | Correlation and covariance heatmaps |
| `plot_scree(explained_ratio, title)` | Bars for variance per component, a red cumulative line, and a 90% reference line | PCA |
| `plot_pca_projection(scores, labels, title, label_name)` | Scatter of PC1 vs PC2 coloured Pass (green) / Fail (red) | PCA |

The trend over the three exams (mean G1, G2, G3) is drawn directly in the notebook with Matplotlib, because it uses the three grade columns as a time axis.

How to read the plots:
- Boxplot by `failures`: the median G3 falls as the number of failures rises.
- Scatter G3 vs G2: points lie close to a rising line (r = 0.91), so the previous grade predicts the final one well. The horizontal row of points at G3 = 0 shows the dropouts.
- Correlation heatmap: values near +1 or -1 show strong linear association. The G1/G2/G3 block is strongly red.
- Covariance heatmap: same pattern, but values depend on the variable scales (absences has a large variance, so it dominates).

### 3.4 `probability_analysis.py`

Events are boolean Series (one True/False per student), so a probability is the mean of the Series.

| Function | Formula / meaning |
|---|---|
| `basic_probability(event)` | P(A) = students with A / all students |
| `joint_probability(a, b)` | P(A and B) = fraction where both are True |
| `conditional_probability(a, given_b)` | P(A given B) = P(A and B) / P(B). Raises an error if P(B) = 0 |
| `bayes_theorem(p_a, p_b_given_a, p_b)` | P(A given B) = P(B given A) x P(A) / P(B) |
| `total_probability(p_b_given_a, p_a, p_b_given_not_a)` | P(B) = P(B given A) P(A) + P(B given not A) P(not A) |
| `probability_table(events)` | Table of P for a dictionary of events |
| `conditional_table(df, event, group_col)` | P(event given group = value) for every value of a column, with group sizes |
| `independence_check(a, b, tol)` | Compares P(A and B) with P(A) x P(B). If they differ by more than `tol` (0.01), the events are treated as dependent. |

Events used: Pass (G3 >= 10), High study (studytime >= 3), Past failure (failures > 0), Passed G1 (G1 >= 10), Wants higher education.

Main results:
- P(Pass) = 0.780.
- P(Pass | Mathematics) = 0.671 and P(Pass | Portuguese) = 0.846.
- P(Pass | past failure) = 0.448 against P(Pass | no failure) = 0.850.
- P(Pass | passed G1) = 0.949 against P(Pass | failed G1) = 0.358.

**Bayes example.** The prior is P(Pass) = 0.780. The likelihoods are P(G1 pass | Pass) = 0.869 and P(G1 pass | Fail) = 0.165. The evidence from total probability is P(G1 pass) = 0.869 x 0.780 + 0.165 x 0.220 = 0.714. The posterior is 0.869 x 0.780 / 0.714 = 0.949. The notebook also computes P(Pass | G1 pass) directly from the data and gets the same number, which confirms the formula and the code. In plain words: passing the first exam raises a student's chance of passing the final from 78% to 95%.

A second Bayes calculation gives P(Fail | past failure) = 0.552, against a prior P(Fail) of 0.220.

### 3.5 `inferential_stats.py`

| Function | Method | Details |
|---|---|---|
| `mean_confidence_interval(x, confidence)` | t-interval for a mean | mean +/- t(critical, n-1) x standard error |
| `proportion_confidence_interval(successes, n, confidence)` | Normal-approximation interval | p +/- z x sqrt(p(1-p)/n), clipped to [0, 1] |
| `one_sample_ttest(x, popmean)` | One-sample t-test | `scipy.stats.ttest_1samp` |
| `two_sample_ttest(a, b)` | Welch t-test | `ttest_ind(equal_var=False)`, plus Cohen's d = difference of means / pooled standard deviation |
| `one_proportion_ztest(successes, n, p0)` | z-test for a proportion | z = (p-hat - p0) / sqrt(p0(1-p0)/n), two-sided p-value from the normal distribution |
| `chi_square_test(df, col_a, col_b)` | Chi-square test of independence | Builds a contingency table with `pd.crosstab`, calls `chi2_contingency`, adds Cramer's V = sqrt(chi2 / (n (min(rows, cols) - 1))) |
| `one_way_anova(df, value_col, group_col)` | One-way ANOVA | `f_oneway` on the groups, plus eta squared = SS between / SS total |
| `interpret_p(p, alpha)` | Text decision | Rejects H0 when p < alpha |

Each test in the notebook states H0, then prints the statistic, the p-value and a decision. Significance (p-value) says whether an effect is likely real. The effect size (Cohen's d, Cramer's V, eta squared) says whether it is large enough to matter. Rough guide: d 0.2 small, 0.5 medium, 0.8 large; V 0.1 small, 0.3 medium; eta squared 0.01 small, 0.06 medium, 0.14 large.

| Test | Result | Reading |
|---|---|---|
| 95% CI for mean G3 | 11.11 to 11.58 | The true mean lies in this range with 95% confidence. |
| 95% CI for pass rate | 75.5% to 80.5% | |
| t-test, mean G3 = 10 | p < 0.001 | The average grade is significantly above the pass mark. |
| Welch t-test, boys vs girls | p = 0.31 | Not significant. |
| Welch t-test, Mathematics vs Portuguese | p < 0.001 (means 10.42 vs 11.91) | Portuguese grades are higher. |
| Chi-square, subject vs result | p < 0.001, V = 0.20 | Pass rate depends on subject (small-to-medium effect). |
| Welch t-test, internet yes vs no | p < 0.001 (means 11.55 vs 10.53) | Significant, small effect. |
| z-test, pass rate = 0.60 | p < 0.001 | Pass rate is significantly higher than 60%. |
| Chi-square, `higher` vs result | p < 0.001, V = 0.21 | Dependent, small-to-medium effect. |
| Chi-square, past failure vs result | p < 0.001, V = 0.37 | Dependent, medium effect. |
| ANOVA, G3 by `studytime` | p < 0.001, eta squared = 0.029 | Significant, small effect. |
| ANOVA, G3 by `failures` | p < 0.001, eta squared = 0.165 | Significant, large effect. |
| ANOVA, G3 by `Medu` | p < 0.001, eta squared = 0.047 | Significant, small effect. |

Assumptions: the sample is treated as random, and the t-tests assume the sample mean is approximately normal (reasonable at n = 1,044 by the central limit theorem). Welch's version does not require equal variances. The grade distribution is not perfectly normal because of the zeros, and the ANOVA group sizes are unequal, so the p-values are approximate. About 382 students appear in both subjects, so the pooled tests treat partly dependent rows as independent. This makes the p-values somewhat too small. The chi-square test requires expected counts of at least 5. The `higher = no` group has 89 records, so its expected counts are above 5.

### 3.6 `linear_algebra_pca.py`

PCA is built from first principles with NumPy (not scikit-learn), so each linear algebra step is visible.

| Function | Maths |
|---|---|
| `to_matrix(df, cols)` | Data matrix X with n rows (students) and p columns (variables), here 1,044 x 16 |
| `mean_center(X)` | Xc = X - column means. Each column then has mean 0. |
| `standardize(X)` | Z = Xc / standard deviation, so each variable has mean 0 and variance 1 |
| `covariance_matrix(X)` | C = (Xc transposed times Xc) / (n - 1). Entry (i, j) is the covariance of variables i and j. |
| `correlation_matrix(X)` | R = C / (s_i s_j), covariance rescaled to the range -1 to 1 |
| `eigen_decomposition(M)` | `np.linalg.eigh` for a symmetric matrix, then sort eigenvalues from large to small and reorder eigenvectors. Solves M v = lambda v. |
| `explained_variance(eigenvalues)` | lambda_i / sum of lambdas, the share of variance of each component |
| `select_components(eigenvalues, threshold)` | Smallest k whose cumulative explained variance reaches the threshold (0.90) |
| `kaiser_components(eigenvalues)` | Number of eigenvalues above 1 |
| `pca_scores(Z, eigenvectors, k)` | Scores = Z times the first k eigenvectors. These are the student coordinates in PC space. |
| `loadings_table(eigenvectors, names, k)` | Eigenvector entries per variable, showing which variables build each component |
| `check_against_numpy(X)` | Verifies the manual covariance and correlation against `np.cov` and `np.corrcoef` (both True) |

Why use the correlation matrix: the variables have different units (absences ranges up to 75, studytime up to 4). PCA on the covariance matrix would let absences dominate. Using the correlation matrix is the same as running PCA on standardized data.

Checks in the notebook:
- Column means after centering are 0.
- `R v1 = lambda1 v1` holds for the first eigenpair.
- The eigenvalues sum to 16, the trace of R and the number of variables.

Results:
- PC1 (eigenvalue 3.49, 21.8% of the variance) is driven by G1, G2, G3 (positive) and failures (negative). It is an academic performance axis.
- PC2 (12.4%) is driven by Walc, Dalc, goout and freetime. It is a social and alcohol use axis.
- PC3 (9.6%) is driven by Medu and Fedu, the parents' education axis.
- Six components have eigenvalues above 1, and 11 components are needed for 90% of the variance. The variables are not highly redundant, so strong dimensionality reduction loses information. The first two components keep 34.2%.
- In the 2-D PCA plot, Pass students lie mostly on the positive side of PC1 and Fail students on the negative side, but with overlap, since PC2 does not relate to grades.

---

## 4. Notebook walkthrough

| Section | Cells | What happens |
|---|---|---|
| Title and module table | markdown | Dataset source, module list |
| Setup | 1 code cell | Adds `modules/` to the import path, imports libraries and the six modules under short names (`dl`, `ds`, `viz`, `pa`, `inf`, `la`) |
| 1. Data understanding | code cells | Load and stack both files, add derived columns, overview, preview with `head(10)`, variable types, per-column summary, target variable |
| 2. Descriptive statistics | code cells | Central tendency, dispersion, five-number summary, IQR outlier report, list of absence outliers, zero-grade count |
| 3. Visualizations | 22 plots | Section 3.1 distribution and comparison, 3.2 relationship and trend, 3.3 heatmaps. Scree and PCA plots appear in section 6. |
| 4. Probability | code cells | Basic, joint, conditional probabilities, independence check, two Bayes examples |
| 5. Inferential statistics | code cells | Confidence intervals, 6 hypothesis tests, 3 ANOVAs |
| 6. Linear algebra and PCA | code cells | Matrix, centering, covariance and correlation, eigen decomposition, scree plot, projection, loadings |
| 7. Insights | markdown | Patterns, anomalies, risks, opportunities, limitations, conclusion (text from `insights.md`) |

Pass mark: grades run 0 to 20 and 10 is the pass mark in the Portuguese system. Change it in one place, `add_derived_columns(df, pass_mark=10)`. Note that the probability section uses `df["G3"] >= 10` directly, so change both if you alter the mark.

---

## 5. Design decisions and limits

- **Functions return values instead of printing.** This keeps them reusable. The notebook decides how to display the result.
- **No analysis code is duplicated.** For example, all boxplots use `plot_boxplot`, and all chi-square tests use `chi_square_test`.
- **Welch's t-test** is used instead of Student's t-test because it stays valid when group variances differ.
- **PCA on standardized data** avoids dominance by variables with large scales.
- **Ordinal survey scores are treated as numbers** in the correlation matrix and PCA. This is common practice but is an approximation.
- **The G3 = 0 rows are kept.** Removing them would hide a real group of dropouts. A follow-up analysis could repeat the tests without them.
- **Multiple tests** (about 12) are run at alpha = 0.05 with no correction. Borderline results (sex p = 0.040, internet p = 0.050) may not hold up.
- **Both files are stacked**, not joined. About 382 students appear in both, so those students contribute two rows. A joined version (one row per student, with separate `G3_math` and `G3_por`) would avoid this, but it would drop the students found in only one file and would need a different column layout.
- **Subject is a confounder.** Mathematics and Portuguese have different grade levels, so pooled numbers (such as the overall pass rate of 78%) mix two distributions. The subject plots and tests show the gap.


