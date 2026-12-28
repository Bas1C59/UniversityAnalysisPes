### Patterns and relationships
- **Overall result:** 78.0% of the 1,044 records pass (G3 >= 10). The mean final grade is 11.34 (95% CI 11.11 to 11.58), significantly above the pass mark of 10 (one-sample t-test p < 0.001).
- **Subject matters.** Portuguese has a higher pass rate (84.6%) and a higher mean grade (11.91) than Mathematics (67.1%, 10.42). The difference is significant (Welch t-test p < 0.001, chi-square Cramer's V = 0.20, a small-to-medium effect). Mathematics is the harder subject for this group.
- **Previous exams predict the final result.** G2 and G3 correlate at r = 0.91, and G1, G2, G3 carry the largest loadings on PC1. P(Pass | passed G1) = 0.949 against P(Pass | failed G1) = 0.358. Bayes' theorem lifts the pass probability from the prior of 0.780 to 0.949 after observing a G1 pass.
- **Past failures are the strongest risk factor.** 85% of records with no past failure pass, against 45% of those with one or more (chi-square Cramer's V = 0.37, a medium effect). ANOVA across failure counts gives eta^2 = 0.165, the largest of the three ANOVAs.
- **Study time has a modest positive effect.** Mean G3 rises from 10.6 (under 2 h per week) to 12.5 (5 to 10 h). ANOVA is significant (p < 0.001) but small (eta^2 = 0.029).
- **Parents' education:** G3 differs by mother's education (ANOVA p < 0.001, eta^2 = 0.047, a small effect). Medu and Fedu load together on PC3.
- **Motivation:** 81% of students who want higher education pass, against 48% of those who do not (chi-square p < 0.001, V = 0.21). Only 89 records (8.5%) answered "no".
- **Home internet:** students with internet score about 1.0 point higher (p < 0.001), but this may reflect family background rather than internet use.
- **No gender gap:** girls average 11.45 and boys 11.20, which is not significant (p = 0.31).

### Anomalies and risks
- **53 records (5.1%) have G3 = 0** (38 in Mathematics, 15 in Portuguese), and 33 of them scored above 0 in G2. These are probably dropouts or missed final exams. With the combined data the IQR rule flags 54 G3 outliers (the zeros plus one other low grade), because the lower fence rises to 4.
- **Absences are heavily right-skewed** (median 2, mean 4.4, maximum 75). The IQR rule flags 54 records (5.2%). Absences have almost no linear correlation with G3 (r = -0.05), so high absence alone is not a useful early-warning signal here.
- **PCA:** PC1 (21.8%) is an "academic performance" axis. PC2 (12.4%) is a "social life and alcohol use" axis (Walc, Dalc, goout). Six components exceed eigenvalue 1 and 11 are needed for 90% of the variance, so the 2-D projection keeps only 34%.
- **Duplicate students:** about 382 students appear in both files. Their Mathematics and Portuguese rows are not independent, so the p-values in the pooled tests are somewhat too small.

### Opportunities (industry relevance)
- An **early-warning system** based on G1 and past failures can flag at-risk students after the first exam. A failed G1 gives only a 36% pass chance.
- **Targeted support** for students with past failures (tutoring, mentoring) addresses the biggest measurable risk group (17.5% of records).
- **Mathematics support:** the lower pass rate in Mathematics shows where extra teaching resources help most.
- Investigate the **G3 = 0 group** to reduce dropout and no-show cases.

### Limitations
- The data come from two Portuguese secondary schools, so the results may not carry over to a university.
- The analysis shows association, not causation. Study time and absences are self-reported.
- Grades are bounded (0-20) and not normally distributed, and ordinal survey scores (1-5) are treated as numeric in the correlation and PCA steps.
- About a dozen tests were run at alpha = 0.05 without multiple-testing correction.
- Students present in both subjects are counted twice.

### Conclusion
Prior exam performance and past failures explain most of the differences in final results. Subject, study time and family background add smaller effects. Institutions can use the first-period grade and failure history to identify at-risk students early, and can direct extra support to Mathematics.
