"""Builds the project report PDF (University_Examination_Result_Analysis_Report.pdf)."""
import sys

import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

sys.path.insert(0, "modules")
import data_loader as dl
import descriptive_stats as ds
import inferential_stats as inf
import linear_algebra_pca as la
import probability_analysis as pa

NAVY = colors.HexColor("#1F3A5F")
raw = dl.load_combined({"Mathematics": "data/student-mat.csv", "Portuguese": "data/student-por.csv"})
df = dl.add_derived_columns(raw)
passed = df["G3"] >= 10

ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=10.5, leading=15, spaceAfter=6)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], textColor=NAVY, fontSize=17, spaceBefore=10, spaceAfter=8)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=NAVY, fontSize=13, spaceBefore=8, spaceAfter=4)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=2, spaceAfter=3)
caption = ParagraphStyle("caption", parent=body, fontSize=9, textColor=colors.grey, alignment=1)
title_style = ParagraphStyle("title", parent=ss["Title"], textColor=NAVY, fontSize=28, leading=34)

story = []
P = lambda t, s=body: story.append(Paragraph(t, s))
B = lambda items: [story.append(Paragraph(i, bullet, bulletText="\u2022")) for i in items]


def fig(name, caption_text, width_cm=13.5):
    path = f"figures/{name}.png"
    w, h = PILImage.open(path).size
    width = width_cm * cm
    story.append(Image(path, width=width, height=width * h / w))
    story.append(Paragraph(caption_text, caption))
    story.append(Spacer(1, 6))


def tbl(rows, col_widths=None, font=9):
    t = Table([[str(c) for c in r] for r in rows], colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), font), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF3F8")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(t)
    story.append(Spacer(1, 10))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.2 * cm, "University Examination Result Analysis")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


# ---------- Cover ----------
story.append(Spacer(1, 6 * cm))
P("University Examination Result Analysis", title_style)
P("Project report: statistics, probability, inference, linear algebra and PCA",
  ParagraphStyle("sub", parent=body, fontSize=14, alignment=1, textColor=colors.grey))
story.append(Spacer(1, 2 * cm))
P("Programming for Data Science (PDS) and AMES Mini Project",
  ParagraphStyle("sub2", parent=body, fontSize=12, alignment=1))
story.append(PageBreak())

# ---------- Contents ----------
P("Contents", h1)
B(["1. Introduction and dataset", "2. Data understanding", "3. Descriptive statistical analysis",
   "4. Data visualizations", "5. Probability analysis", "6. Inferential statistics",
   "7. Linear algebra component and PCA", "8. Insights, limitations and conclusion",
   "9. Project structure (modular design)", "References"])

# ---------- 1 ----------
P("1. Introduction and dataset", h1)
P("This project analyses university examination results to find out which factors are linked to a "
  "student's final grade and which students are at risk of failing. The analysis follows the AMES "
  "mini project steps (data understanding, descriptive statistics, visualizations, probability, "
  "inferential statistics, linear algebra and PCA, insights) and the PDS requirement of user-defined "
  "functions and modules.")
P("<b>Source.</b> The data is the <i>Student Performance</i> dataset by P. Cortez and A. Silva (2008), "
  "from the UCI Machine Learning Repository "
  "(https://archive.ics.uci.edu/dataset/320/student+performance). It contains two files: Mathematics "
  "(395 students) and Portuguese (649 students). Both were stacked into one table of 1,044 records, "
  "with an added <i>subject</i> column. About 382 students appear in both files. The data comes from two "
  "Portuguese secondary schools and is used here as a stand-in for university results.")
P("Grades <b>G1</b> and <b>G2</b> are period exams and <b>G3</b> is the final exam, all on a 0 to 20 scale. "
  "A student passes when G3 is at least 10. The variables describe the student, family, study habits, "
  "lifestyle and attendance.")

# ---------- 2 ----------
P("2. Data understanding", h1)
ov = dl.data_overview(raw)
groups = dl.classify_variables(raw)
tbl([["Item", "Value"], ["Observations", f"{ov['observations (rows)']:,}"],
     ["Variables", ov["variables (columns)"]], ["Missing values", ov["missing values"]],
     ["Duplicate rows", ov["duplicate rows"]],
     ["Target variables", "G3 (final grade) and Pass/Fail result (G3 >= 10)"]], [6 * cm, 9 * cm])
tbl([["Variable type", "Count", "Examples"],
     ["Discrete numerical", len(groups["discrete numerical"]), "age, failures, G1, G2, G3"],
     ["Continuous / count", len(groups["continuous numerical"]), "absences"],
     ["Ordinal categorical", len(groups["ordinal categorical"]), "studytime, Medu, Fedu, famrel, Walc"],
     ["Nominal categorical", len(groups["nominal categorical"]), "sex, school, higher, internet, subject"]],
    [4.5 * cm, 2 * cm, 9 * cm])
P("The data is multivariate and cross-sectional (one row per student per subject). G1, G2 and G3 are "
  "consecutive exams, so they also give a short time trend. A preview of the first rows:")
prev = df[["subject", "sex", "age", "studytime", "failures", "absences", "G1", "G2", "G3", "result"]].head(6)
tbl([list(prev.columns)] + prev.values.tolist(), font=8)

# ---------- 3 ----------
P("3. Descriptive statistical analysis", h1)
cols = ["absences", "failures", "studytime", "G1", "G2", "G3"]
ct, dp, fn = ds.central_tendency(df, cols), ds.dispersion(df, cols), ds.five_number_summary(df, cols)
rows = [["Variable", "Mean", "Median", "Variance", "Std dev", "IQR", "Min", "Q1", "Q3", "Max"]]
for c in cols:
    rows.append([c, ct.loc[c, "mean"], ct.loc[c, "median"], dp.loc[c, "variance"], dp.loc[c, "std dev"],
                 dp.loc[c, "IQR"], fn.loc[c, "min"], fn.loc[c, "Q1"], fn.loc[c, "Q3"], fn.loc[c, "max"]])
tbl(rows, font=8)
P("The final grade has a mean of 11.34, a median of 11 and a standard deviation of 3.86. The grade "
  "distribution is slightly left-skewed because of students with a zero. Absences have a mean of 4.4 but "
  "a median of 2, so a few very high values pull the mean up (maximum 75).")
P("<b>Outliers (IQR rule).</b> A value is an outlier if it lies below Q1 - 1.5 IQR or above Q3 + 1.5 IQR.", body)
rep = ds.outlier_report(df, ["absences", "G2", "G3", "studytime", "failures"])
rows = [["Variable", "Q1", "Q3", "IQR", "Lower fence", "Upper fence", "Outliers", "%"]]
for v, r in rep.iterrows():
    rows.append([v, r["Q1"], r["Q3"], r["IQR"], r["lower fence"], r["upper fence"], int(r["outliers"]), r["% outliers"]])
tbl(rows, font=8)
B(["G3: the 54 outliers are almost all students with G3 = 0 (53 students: 38 in Mathematics, 15 in Portuguese). "
   "33 of them scored above zero in G2, so they are likely dropouts or students who missed the final exam.",
   "Absences: 54 outliers (5.2%). These are genuine values and were kept.",
   "Failures: the IQR is 0 because most students have no failure, so every non-zero value is flagged. "
   "The rule is not meaningful for this variable."])

# ---------- 4 ----------
story.append(PageBreak())
P("4. Data visualizations", h1)
P("4.1 Distribution and comparison plots", h2)
fig("hist_g3", "Figure 1. Distribution of the final grade, with mean and median.", 12)
fig("box_subject", "Figure 2. Final grade by subject. Portuguese grades are higher.", 11)
fig("box_failures", "Figure 3. Final grade by number of past failures. Grades fall as failures rise.", 11)
fig("count_subject", "Figure 4. Number of records per subject.", 9)
P("4.2 Relationship and trend plots", h2)
fig("scatter_g2_g3", "Figure 5. G3 against G2 (r = 0.91). The row of points at G3 = 0 shows the dropouts.", 12)
fig("trend", "Figure 6. Mean grade across the three exams.", 9)
fig("line_studytime", "Figure 7. Mean final grade by weekly study time.", 10)
fig("grouped_sex", "Figure 8. Grouped bar chart: mean G3 by subject and sex.", 10)
fig("stack_subject", "Figure 9. Stacked bar chart: Pass/Fail share by subject.", 10)
fig("stack_failures", "Figure 10. Stacked bar chart: Pass/Fail share by number of past failures.", 11)
P("4.3 Multivariate and statistical plots", h2)
fig("corr", "Figure 11. Correlation heatmap of the 16 numeric variables.", 14)
P("G1, G2 and G3 are strongly correlated (G2 and G3: r = 0.91). Failures correlate negatively with grades. "
  "Absences are almost uncorrelated with G3 (r = -0.05). The scree plot and PCA projection are in Section 7.")

# ---------- 5 ----------
P("5. Probability analysis", h1)
P("Events: Pass = G3 >= 10; High study = studytime >= 3 (more than 5 hours a week); Past failure = failures > 0; "
  "Passed G1 = G1 >= 10.")
ev_high, ev_fail, ev_g1 = df.studytime >= 3, df.failures > 0, df.G1 >= 10
tbl([["Probability", "Value"],
     ["P(Pass)", f"{pa.basic_probability(passed):.3f}"],
     ["P(Pass and High study)", f"{pa.joint_probability(passed, ev_high):.3f}"],
     ["P(Pass | Mathematics)", f"{pa.conditional_probability(passed, df.subject == 'Mathematics'):.3f}"],
     ["P(Pass | Portuguese)", f"{pa.conditional_probability(passed, df.subject == 'Portuguese'):.3f}"],
     ["P(Pass | High study)", f"{pa.conditional_probability(passed, ev_high):.3f}"],
     ["P(Pass | Past failure)", f"{pa.conditional_probability(passed, ev_fail):.3f}"],
     ["P(Pass | No past failure)", f"{pa.conditional_probability(passed, ~ev_fail):.3f}"],
     ["P(Pass | Passed G1)", f"{pa.conditional_probability(passed, ev_g1):.3f}"],
     ["P(Pass | Failed G1)", f"{pa.conditional_probability(passed, ~ev_g1):.3f}"]], [8 * cm, 4 * cm])
p_pass = pa.basic_probability(passed)
l1, l0 = pa.conditional_probability(ev_g1, passed), pa.conditional_probability(ev_g1, ~passed)
p_ev = pa.total_probability(l1, p_pass, l0)
post = pa.bayes_theorem(p_pass, l1, p_ev)
P("<b>Bayes' theorem.</b> A student passed the first exam. What is the probability of passing the final? "
  "P(Pass | G1 pass) = P(G1 pass | Pass) x P(Pass) / P(G1 pass).")
tbl([["Term", "Meaning", "Value"],
     ["P(Pass)", "prior", f"{p_pass:.3f}"],
     ["P(G1 pass | Pass)", "likelihood", f"{l1:.3f}"],
     ["P(G1 pass | Fail)", "likelihood", f"{l0:.3f}"],
     ["P(G1 pass)", "evidence (total probability)", f"{p_ev:.3f}"],
     ["P(Pass | G1 pass)", "posterior", f"{post:.3f}"]], [5 * cm, 6 * cm, 3 * cm])
P(f"Passing the first exam raises the pass probability from {p_pass*100:.0f}% to {post*100:.0f}%. The direct count "
  "from the data gives the same posterior, which confirms the calculation. A failed G1 leaves only a 36% chance "
  "of passing. A second Bayes calculation gives P(Fail | past failure) = 0.552 against a prior P(Fail) of 0.220.")
P("Pass and High study are not independent: P(Pass and High study) = 0.184, while P(Pass) x P(High study) = 0.167.")

# ---------- 6 ----------
P("6. Inferential statistics", h1)
P("Significance level alpha = 0.05. Welch's t-test is used for two groups because it does not need equal "
  "variances. Effect sizes (Cohen's d, Cramer's V, eta squared) show whether a significant result is also large.")
m, lo, hi = inf.mean_confidence_interval(df.G3)
m99 = inf.mean_confidence_interval(df.G3, 0.99)
pp, plo, phi = inf.proportion_confidence_interval(int(passed.sum()), len(df))
t1 = inf.one_sample_ttest(df.G3, 10)
t_sub = inf.two_sample_ttest(df.loc[df.subject == "Mathematics", "G3"], df.loc[df.subject == "Portuguese", "G3"])
t_sex = inf.two_sample_ttest(df.loc[df.sex == "M", "G3"], df.loc[df.sex == "F", "G3"])
t_net = inf.two_sample_ttest(df.loc[df.internet == "yes", "G3"], df.loc[df.internet == "no", "G3"])
z = inf.one_proportion_ztest(int(passed.sum()), len(df), 0.60)
c_fail = inf.chi_square_test(df.assign(hf=np.where(df.failures > 0, "F", "N")), "hf", "result")
c_high = inf.chi_square_test(df, "higher", "result")
c_sub = inf.chi_square_test(df, "subject", "result")
an = {g: inf.one_way_anova(df, "G3", g) for g in ["studytime", "failures", "Medu"]}
fp = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"
tbl([["Test", "Null hypothesis", "Result", "Decision"],
     ["95% CI, mean G3", "", f"{m:.2f} [{lo:.2f}, {hi:.2f}]", ""],
     ["99% CI, mean G3", "", f"{m99[0]:.2f} [{m99[1]:.2f}, {m99[2]:.2f}]", ""],
     ["95% CI, pass rate", "", f"{pp:.3f} [{plo:.3f}, {phi:.3f}]", ""],
     ["One-sample t", "mean G3 = 10", f"t = {t1['t statistic']:.2f}, p {fp(t1['p-value'])}", "reject"],
     ["Welch t", "Math = Portuguese", f"p {fp(t_sub['p-value'])}, d = {t_sub[chr(67)+'ohen'+chr(39)+'s d']:.2f}", "reject"],
     ["Welch t", "boys = girls", f"p = {t_sex['p-value']:.2f}", "not significant"],
     ["Welch t", "internet yes = no", f"p {fp(t_net['p-value'])}, d = {t_net[chr(67)+'ohen'+chr(39)+'s d']:.2f}", "reject"],
     ["z-test", "pass rate = 0.60", f"z = {z['z statistic']:.2f}, p {fp(z['p-value'])}", "reject"],
     ["Chi-square", "result indep. of subject", f"p {fp(c_sub['p-value'])}, V = {c_sub[chr(67)+'ramer'+chr(39)+'s V']:.2f}", "reject"],
     ["Chi-square", "result indep. of higher edu.", f"p {fp(c_high['p-value'])}, V = {c_high[chr(67)+'ramer'+chr(39)+'s V']:.2f}", "reject"],
     ["Chi-square", "result indep. of past failure", f"p {fp(c_fail['p-value'])}, V = {c_fail[chr(67)+'ramer'+chr(39)+'s V']:.2f}", "reject"],
     ["ANOVA", "G3 same across study time", f"F = {an['studytime']['F statistic']:.1f}, p {fp(an['studytime']['p-value'])}, eta2 = {an['studytime']['eta squared']:.3f}", "reject"],
     ["ANOVA", "G3 same across failures", f"F = {an['failures']['F statistic']:.1f}, p {fp(an['failures']['p-value'])}, eta2 = {an['failures']['eta squared']:.3f}", "reject"],
     ["ANOVA", "G3 same across mother's edu.", f"F = {an['Medu']['F statistic']:.1f}, p {fp(an['Medu']['p-value'])}, eta2 = {an['Medu']['eta squared']:.3f}", "reject"]],
    [2.6 * cm, 4.6 * cm, 6.4 * cm, 2.6 * cm], font=8)
B(["The mean final grade (11.34) is significantly above the pass mark.",
   "Portuguese has significantly higher grades than Mathematics (means 11.91 and 10.42).",
   "Past failures have the largest effect: Cramer's V = 0.37 and eta squared = 0.165.",
   "Study time and mother's education are significant but small (eta squared 0.029 and 0.047).",
   "There is no significant gender gap in the final grade."])
P("<i>Caution:</i> about 382 students appear in both subjects, so the pooled tests treat partly dependent rows as "
  "independent and the p-values are somewhat too small.")

# ---------- 7 ----------
P("7. Linear algebra component and PCA", h1)
cols16 = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime",
          "goout", "Dalc", "Walc", "health", "absences", "G1", "G2", "G3"]
X = la.to_matrix(df, cols16)
R = la.correlation_matrix(X)
vals, vecs = la.eigen_decomposition(R)
ratio = la.explained_variance(vals)
P(f"<b>Matrix form.</b> The 16 numeric variables form a data matrix X of size {X.shape[0]:,} x {X.shape[1]}. "
  "Each column is mean-centered. The covariance matrix is C = Xc<super>T</super> Xc / (n - 1). The "
  "correlation matrix is R = C divided by the products of standard deviations. Both match NumPy's "
  f"np.cov and np.corrcoef: {la.check_against_numpy(X)}. PCA uses the correlation matrix because the variables "
  "have different scales. The eigenvalues sum to 16, the trace of R, and R v = lambda v holds for each pair.")
rows = [["Component", "Eigenvalue", "Variance %", "Cumulative %"]]
cum = np.cumsum(ratio) * 100
for i in range(8):
    rows.append([f"PC{i+1}", f"{vals[i]:.3f}", f"{ratio[i]*100:.1f}", f"{cum[i]:.1f}"])
tbl(rows, [3 * cm, 3 * cm, 3 * cm, 3 * cm])
fig("scree", "Figure 12. Scree plot with cumulative explained variance.", 11)
fig("pca", "Figure 13. 2-D PCA projection, coloured by Pass/Fail.", 11)
load = la.loadings_table(vecs, cols16, 3)
top = load.reindex(load["PC1"].abs().sort_values(ascending=False).index).head(8)
tbl([["Variable", "PC1", "PC2", "PC3"]] + [[i] + list(r) for i, r in top.iterrows()], [4 * cm, 3 * cm, 3 * cm, 3 * cm])
B([f"PC1 ({ratio[0]*100:.1f}%) is an academic performance axis: G1, G2, G3 positive, failures negative.",
   f"PC2 ({ratio[1]*100:.1f}%) is a social life and alcohol axis (Walc, Dalc, goout).",
   f"PC3 ({ratio[2]*100:.1f}%) reflects parents' education (Medu, Fedu).",
   f"{la.kaiser_components(vals)} components have eigenvalue above 1 and {la.select_components(vals, 0.9)} are needed for 90% of the variance. "
   f"The first two components keep only {cum[1]:.1f}%, so the variables carry mostly separate information.",
   "In the 2-D projection, Pass students lie mostly on the positive side of PC1 and Fail students on the negative side, with overlap."])

# ---------- 8 ----------
P("8. Insights, limitations and conclusion", h1)
P("Patterns and relationships", h2)
B(["78% of the records pass. Portuguese (85%) is easier than Mathematics (67%).",
   "Previous exams predict the final result. After passing G1 the pass probability is 95%. After failing G1 it is 36%.",
   "Past failures are the strongest risk factor: 85% pass without a past failure, 45% with one.",
   "Study time has a modest positive effect. Mean G3 rises from 10.6 (under 2 hours) to 12.5 (5 to 10 hours).",
   "Students who want higher education pass more often (81% against 48%).",
   "Students with home internet score about one point higher, which may reflect family background."])
P("Anomalies and risks", h2)
B(["53 students (5.1%) have G3 = 0, probably dropouts or missed exams.",
   "Absences are heavily right-skewed and have almost no correlation with G3 (r = -0.05)."])
P("Opportunities", h2)
B(["Early-warning flag after the first exam, based on G1 and past failures.",
   "Tutoring and mentoring for students with past failures (17.5% of records).",
   "Extra support for Mathematics, where the pass rate is lowest.",
   "Follow-up of the zero-grade group to reduce dropout."])
P("Limitations", h2)
B(["Secondary-school data from two Portuguese schools, not a university.",
   "Association, not causation. Study time and absences are self-reported.",
   "Grades are bounded and not normal. Survey scores (1 to 5) are treated as numbers in PCA.",
   "About 382 students are counted twice, and about a dozen tests were run with no multiple-testing correction."])
P("Conclusion", h2)
P("Prior exam performance and past failures explain most of the differences in final results. Subject, study time "
  "and family background add smaller effects. Institutions can use first-period grades and failure history to "
  "identify at-risk students early and direct support, especially in Mathematics.")

# ---------- 9 ----------
P("9. Project structure (modular design)", h1)
tbl([["File", "Purpose"],
     ["University_Examination_Result_Analysis.ipynb", "Main notebook (the analysis, with outputs)"],
     ["modules/data_loader.py", "Load and stack files, derive columns, classify variables"],
     ["modules/descriptive_stats.py", "Central tendency, dispersion, five-number summary, outliers"],
     ["modules/visualization.py", "All plots"],
     ["modules/probability_analysis.py", "Basic, conditional, Bayes probability"],
     ["modules/inferential_stats.py", "Confidence intervals, t / z / chi-square tests, ANOVA"],
     ["modules/linear_algebra_pca.py", "Matrices, covariance, eigen decomposition, PCA"],
     ["EXPLANATION.md", "Detailed explanation of the code"],
     ["data/", "student-mat.csv, student-por.csv"]], [7 * cm, 9 * cm])

P("References", h1)
P("P. Cortez and A. Silva. Using Data Mining to Predict Secondary School Student Performance. In A. Brito and "
  "J. Teixeira (Eds.), Proceedings of 5th Future Business Technology Conference (FUBUTEC 2008), pp. 5-12, "
  "Porto, Portugal, April 2008. Dataset: https://archive.ics.uci.edu/dataset/320/student+performance")

doc = SimpleDocTemplate("University_Examination_Result_Analysis_Report.pdf", pagesize=A4,
                        leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                        title="University Examination Result Analysis")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("PDF saved")
