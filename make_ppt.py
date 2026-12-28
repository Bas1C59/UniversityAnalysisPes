"""Builds University_Examination_Result_Analysis.pptx from the saved figures and module results."""
import sys

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt
from PIL import Image

sys.path.insert(0, "modules")
import data_loader as dl
import descriptive_stats as ds
import inferential_stats as inf
import linear_algebra_pca as la
import probability_analysis as pa

NAVY, TEAL, GREY, WHITE = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0x1B, 0x8A, 0x8F), RGBColor(0x44, 0x44, 0x44), RGBColor(255, 255, 255)

raw = dl.load_combined({"Mathematics": "data/student-mat.csv", "Portuguese": "data/student-por.csv"})
df = dl.add_derived_columns(raw)
passed = df["G3"] >= 10

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def textbox(slide, left, top, width, height, lines, size=18, color=GREY, bold=False, bullet=True):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ("\u2022 " if bullet else "") + line
        p.font.size, p.font.color.rgb, p.font.bold = Pt(size), color, bold
        p.space_after = Pt(8)
    return tb


def new_slide(title):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(1.1))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    textbox(s, 0.5, 0.2, 12.3, 0.8, [title], size=30, color=WHITE, bold=True, bullet=False)
    return s


def image(slide, name, left, top, max_w, max_h):
    path = f"figures/{name}.png"
    w, h = Image.open(path).size
    scale = min(max_w / w, max_h / h)
    slide.shapes.add_picture(path, Inches(left), Inches(top), Inches(w * scale), Inches(h * scale))


def table(slide, rows, left, top, width, col_widths=None, size=13, row_h=0.4):
    nr, nc = len(rows), len(rows[0])
    shape = slide.shapes.add_table(nr, nc, Inches(left), Inches(top), Inches(width), Inches(row_h * nr))
    t = shape.table
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.text = str(val)
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(size)
                p.font.bold = r == 0
                p.font.color.rgb = WHITE if r == 0 else GREY
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r == 0 else (RGBColor(0xEE, 0xF3, 0xF8) if r % 2 else WHITE)
    if col_widths:
        for i, w in enumerate(col_widths):
            t.columns[i].width = Inches(w)


# 1 Title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
textbox(s, 0.8, 2.3, 11.5, 1.5, ["University Examination Result Analysis"], size=44, color=WHITE, bold=True, bullet=False)
textbox(s, 0.8, 3.7, 11.5, 1.0, ["Statistical analysis, probability, inference and PCA of student exam results"], size=22, color=RGBColor(0xBF, 0xD7, 0xEA), bullet=False)
textbox(s, 0.8, 5.4, 11.5, 1.0, ["Programming for Data Science (PDS) and AMES Mini Project"], size=18, color=WHITE, bullet=False)

# 2 Objective and dataset
s = new_slide("Objective and dataset")
textbox(s, 0.6, 1.4, 6.3, 5.5, [
    "Goal: find what drives exam results and which students are at risk",
    "Source: UCI Machine Learning Repository, Student Performance (Cortez & Silva, 2008)",
    "Two files stacked: Mathematics (395) + Portuguese (649) = 1,044 records, 33 variables + subject",
    "Grades G1, G2, G3 on a 0-20 scale. Pass mark: G3 >= 10",
    "Target: G3 (final grade) and derived Pass/Fail result",
], size=19)
table(s, [["Item", "Value"], ["Records", "1,044"], ["Variables", "34"], ["Missing values", "0"],
          ["Pass rate", f"{passed.mean()*100:.1f}%"], ["Mean G3", f"{df.G3.mean():.2f}"],
          ["Students in both subjects", "about 382"]], 7.3, 1.6, 5.4, [3.0, 2.4], size=15, row_h=0.5)

# 3 Data understanding
s = new_slide("1. Data understanding")
groups = dl.classify_variables(raw)
table(s, [["Variable type", "Count", "Examples"],
          ["Discrete numerical", len(groups["discrete numerical"]), "age, failures, G1, G2, G3"],
          ["Continuous / count", len(groups["continuous numerical"]), "absences"],
          ["Ordinal categorical", len(groups["ordinal categorical"]), "studytime, Medu, Fedu, famrel, Walc"],
          ["Nominal categorical", len(groups["nominal categorical"]) + 0, "sex, school, higher, internet, subject"]],
      0.6, 1.5, 12.1, [3.2, 1.4, 7.5], size=15, row_h=0.55)
textbox(s, 0.6, 4.5, 12, 2.5, [
    "Multivariate, cross-sectional data. One row per student per subject",
    "G1 -> G2 -> G3 are consecutive exams, so they also give a short time trend",
    "No missing values and no duplicate rows",
], size=18)

# 4 Modular design
s = new_slide("Modular program design")
table(s, [["Module", "Purpose"],
          ["data_loader.py", "load and stack files, derive Pass/Fail, classify variables"],
          ["descriptive_stats.py", "mean, median, variance, IQR, five-number summary, outliers"],
          ["visualization.py", "histogram, boxplot, bar, scatter, line, heatmap, scree, PCA plot"],
          ["probability_analysis.py", "basic, conditional and Bayes probability"],
          ["inferential_stats.py", "confidence intervals, t / z / chi-square tests, ANOVA"],
          ["linear_algebra_pca.py", "matrices, covariance, eigen decomposition, PCA"]],
      0.6, 1.5, 12.1, [3.6, 8.5], size=15, row_h=0.6)
textbox(s, 0.6, 6.0, 12, 1, ["The notebook only calls these functions. It contains no analysis logic itself"], size=17)

# 5 Descriptive stats
s = new_slide("2. Descriptive statistics")
cols = ["absences", "G1", "G2", "G3"]
ct, dp, fn = ds.central_tendency(df, cols), ds.dispersion(df, cols), ds.five_number_summary(df, cols)
rows = [["Variable", "Mean", "Median", "Std dev", "IQR", "Min", "Q1", "Q3", "Max"]]
for c in cols:
    rows.append([c, ct.loc[c, "mean"], ct.loc[c, "median"], dp.loc[c, "std dev"], dp.loc[c, "IQR"],
                 fn.loc[c, "min"], fn.loc[c, "Q1"], fn.loc[c, "Q3"], fn.loc[c, "max"]])
table(s, rows, 0.6, 1.5, 12.1, size=15, row_h=0.55)
textbox(s, 0.6, 4.6, 12, 2.5, [
    "G3: mean 11.34, median 11, std dev 3.86. Slightly left-skewed because of zero grades",
    "Absences: mean 4.4 but median 2, so a long right tail (maximum 75)",
    "Grades fall slightly from G1 to G3 on average",
], size=18)

# 6 Outliers
s = new_slide("Outlier detection (IQR rule)")
rep = ds.outlier_report(df, ["absences", "G2", "G3", "studytime"])
rows = [["Variable", "Lower fence", "Upper fence", "Outliers", "%"]]
for v, r in rep.iterrows():
    rows.append([v, r["lower fence"], r["upper fence"], int(r["outliers"]), r["% outliers"]])
table(s, rows, 0.6, 1.5, 7.0, size=14, row_h=0.5)
textbox(s, 7.9, 1.5, 5, 5, [
    f"{int((df.G3 == 0).sum())} students have G3 = 0 (38 Mathematics, 15 Portuguese)",
    "33 of them scored above 0 in G2, so they are likely dropouts or missed the final",
    "54 absence outliers (5.2%) are real values and were kept",
], size=17)

# 7 distributions
s = new_slide("3. Distribution and comparison plots")
image(s, "hist_g3", 0.4, 1.4, 6.3, 5.5)
image(s, "box_subject", 6.8, 1.4, 6.2, 5.5)

# 8 relationships
s = new_slide("Relationship plots")
image(s, "scatter_g2_g3", 0.4, 1.4, 6.3, 5.5)
image(s, "box_failures", 6.8, 1.4, 6.2, 5.5)

# 9 trends
s = new_slide("Trend and group comparisons")
image(s, "trend", 0.3, 1.4, 4.3, 5.5)
image(s, "line_studytime", 4.5, 1.4, 4.3, 5.5)
image(s, "grouped_sex", 8.7, 1.4, 4.4, 5.5)

# 10 stacked
s = new_slide("Pass/Fail share by subject and past failures")
image(s, "stack_subject", 0.4, 1.4, 6.3, 5.5)
image(s, "stack_failures", 6.8, 1.4, 6.2, 5.5)

# 11 heatmap
s = new_slide("Correlation heatmap")
image(s, "corr", 0.4, 1.3, 7.4, 6.0)
textbox(s, 8.0, 1.6, 5, 5, [
    "G1, G2, G3 are strongly correlated (G2 and G3: r = 0.91)",
    "Failures correlate negatively with grades",
    "Absences are almost uncorrelated with G3 (r = -0.05)",
    "Walc and Dalc (alcohol use) correlate with each other and with going out",
], size=17)

# 12 probability
s = new_slide("4. Probability analysis")
ev = {"high": df.studytime >= 3, "fail": df.failures > 0, "g1": df.G1 >= 10}
rows = [["Probability", "Value"],
        ["P(Pass)", f"{pa.basic_probability(passed):.3f}"],
        ["P(Pass | Mathematics)", f"{pa.conditional_probability(passed, df.subject == 'Mathematics'):.3f}"],
        ["P(Pass | Portuguese)", f"{pa.conditional_probability(passed, df.subject == 'Portuguese'):.3f}"],
        ["P(Pass | high study time)", f"{pa.conditional_probability(passed, ev['high']):.3f}"],
        ["P(Pass | past failure)", f"{pa.conditional_probability(passed, ev['fail']):.3f}"],
        ["P(Pass | no past failure)", f"{pa.conditional_probability(passed, ~ev['fail']):.3f}"],
        ["P(Pass | passed G1)", f"{pa.conditional_probability(passed, ev['g1']):.3f}"],
        ["P(Pass | failed G1)", f"{pa.conditional_probability(passed, ~ev['g1']):.3f}"]]
table(s, rows, 0.6, 1.5, 6.2, [4.2, 2.0], size=15, row_h=0.5)
textbox(s, 7.2, 1.6, 5.7, 5, [
    "Past failures cut the pass chance from 85% to 45%",
    "A failed first exam leaves only a 36% chance of passing",
    "Pass and high study time are not independent: P(A and B) = 0.184 vs P(A)P(B) = 0.167",
], size=17)

# 13 Bayes
p_pass = pa.basic_probability(passed)
l1 = pa.conditional_probability(ev["g1"], passed)
l0 = pa.conditional_probability(ev["g1"], ~passed)
p_ev = pa.total_probability(l1, p_pass, l0)
post = pa.bayes_theorem(p_pass, l1, p_ev)
s = new_slide("Bayes' theorem: passing G1 and passing the final")
textbox(s, 0.6, 1.5, 12, 1, ["P(Pass | G1 pass) = P(G1 pass | Pass) x P(Pass) / P(G1 pass)"], size=24, color=NAVY, bold=True, bullet=False)
table(s, [["Term", "Meaning", "Value"],
          ["Prior P(Pass)", "pass rate before any evidence", f"{p_pass:.3f}"],
          ["P(G1 pass | Pass)", "students who passed the final and passed G1", f"{l1:.3f}"],
          ["P(G1 pass | Fail)", "students who failed the final but passed G1", f"{l0:.3f}"],
          ["Evidence P(G1 pass)", "total probability", f"{p_ev:.3f}"],
          ["Posterior P(Pass | G1 pass)", "updated pass chance", f"{post:.3f}"]],
      0.6, 2.7, 12.1, [3.6, 6.5, 2.0], size=16, row_h=0.55)
textbox(s, 0.6, 6.2, 12, 1, ["Passing the first exam raises the pass chance from 78% to 95%. The direct count from the data gives the same value"], size=17)

# 14 inferential
s = new_slide("5. Inferential statistics (alpha = 0.05)")
m, lo, hi = inf.mean_confidence_interval(df.G3)
pp, plo, phi = inf.proportion_confidence_interval(int(passed.sum()), len(df))
ttest_sub = inf.two_sample_ttest(df.loc[df.subject == "Mathematics", "G3"], df.loc[df.subject == "Portuguese", "G3"])
chi_f = inf.chi_square_test(df.assign(hf=np.where(df.failures > 0, "F", "N")), "hf", "result")
chi_h = inf.chi_square_test(df, "higher", "result")
tt_s = inf.two_sample_ttest(df.loc[df.sex == "M", "G3"], df.loc[df.sex == "F", "G3"])
an = {g: inf.one_way_anova(df, "G3", g) for g in ["studytime", "failures", "Medu"]}
d_sub, v_f, v_h = ttest_sub["Cohen's d"], chi_f["Cramer's V"], chi_h["Cramer's V"]
fmt = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"
table(s, [["Test", "Result", "Decision"],
          ["95% CI mean G3", f"{m:.2f} [{lo:.2f}, {hi:.2f}]", "above pass mark of 10"],
          ["95% CI pass rate", f"{pp:.3f} [{plo:.3f}, {phi:.3f}]", ""],
          ["Welch t: Math vs Portuguese", f"p {fmt(ttest_sub['p-value'])}, d = {d_sub:.2f}", "reject H0"],
          ["Welch t: boys vs girls", f"p = {tt_s['p-value']:.2f}", "not significant"],
          ["Chi-square: past failure vs result", f"p {fmt(chi_f['p-value'])}, V = {v_f:.2f}", "reject H0, medium effect"],
          ["Chi-square: higher edu vs result", f"p {fmt(chi_h['p-value'])}, V = {v_h:.2f}", "reject H0"],
          ["ANOVA: G3 by study time", f"p {fmt(an['studytime']['p-value'])}, eta2 = {an['studytime']['eta squared']:.3f}", "reject H0, small effect"],
          ["ANOVA: G3 by failures", f"p {fmt(an['failures']['p-value'])}, eta2 = {an['failures']['eta squared']:.3f}", "reject H0, large effect"],
          ["ANOVA: G3 by mother's education", f"p {fmt(an['Medu']['p-value'])}, eta2 = {an['Medu']['eta squared']:.3f}", "reject H0, small effect"]],
      0.5, 1.4, 12.3, [4.3, 4.3, 3.7], size=14, row_h=0.5)

# 15 PCA
cols16 = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime",
          "goout", "Dalc", "Walc", "health", "absences", "G1", "G2", "G3"]
X = la.to_matrix(df, cols16)
vals, vecs = la.eigen_decomposition(la.correlation_matrix(X))
ratio = la.explained_variance(vals)
s = new_slide("6. Linear algebra and PCA")
image(s, "scree", 0.3, 1.3, 6.4, 4.2)
image(s, "pca", 6.8, 1.3, 6.2, 4.4)
textbox(s, 0.5, 5.6, 12.3, 1.8, [
    f"Data matrix 1,044 x 16, mean-centered; covariance and correlation matrices built from X^T X / (n-1); eigen decomposition with eigh",
    f"PC1 {ratio[0]*100:.1f}% (academic performance), PC2 {ratio[1]*100:.1f}% (social life and alcohol), PC3 {ratio[2]*100:.1f}% (parents' education)",
    f"{la.kaiser_components(vals)} components have eigenvalue > 1; {la.select_components(vals, 0.9)} are needed for 90% of the variance",
], size=13)

# 16 insights
s = new_slide("7. Key insights")
textbox(s, 0.6, 1.4, 12.2, 5.8, [
    "78% of records pass. Portuguese (85%) is easier than Mathematics (67%)",
    "G1 and past failures are the best early predictors of the final result",
    "Past failures: 85% pass without, 45% with (medium effect)",
    "Study time has a small positive effect. No gender gap (p = 0.31)",
    "Absences alone do not predict grades (r = -0.05)",
    "53 zero grades point to dropout or missed exams and need separate follow-up",
    "Variables carry mostly separate information: 11 components are needed for 90% of the variance",
], size=20)

# 17 recommendations
s = new_slide("Recommendations and industry relevance")
textbox(s, 0.6, 1.4, 12.2, 5.8, [
    "Build an early-warning flag after the first exam using G1 and failure history",
    "Offer tutoring and mentoring to students with past failures (17.5% of records)",
    "Add support resources for Mathematics, where the pass rate is lowest",
    "Investigate the zero-grade group to reduce dropout and no-shows",
    "Collect attendance and study data in a structured way to improve predictions",
], size=21)

# 18 limitations
s = new_slide("Limitations")
textbox(s, 0.6, 1.4, 12.2, 5.8, [
    "Secondary-school data from two Portuguese schools, not a university",
    "About 382 students appear in both subjects, so pooled p-values are somewhat too small",
    "Association only, not causation. Study time and absences are self-reported",
    "Grades are bounded and not normal. Survey scores (1-5) are treated as numbers in PCA",
    "About a dozen tests at alpha = 0.05 without multiple-testing correction",
], size=21)

# 19 conclusion
s = new_slide("Conclusion")
textbox(s, 0.6, 1.6, 12.2, 3, [
    "Prior exam performance and past failures explain most of the differences in final results",
    "Subject, study time and family background add smaller effects",
    "Schools can use first-period grades and failure history to find at-risk students early",
], size=24)
textbox(s, 0.6, 5.6, 12.2, 1.2, ["Dataset: P. Cortez and A. Silva (2008), UCI Machine Learning Repository, archive.ics.uci.edu/dataset/320"], size=14, bullet=False)

prs.save("University_Examination_Result_Analysis.pptx")
print("saved pptx,", len(prs.slides), "slides")


