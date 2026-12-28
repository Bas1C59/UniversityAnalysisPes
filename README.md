<<<<<<< HEAD
# University Examination Result Analysis

Statistical analysis of student exam results for the Programming for Data Science (PDS) and AMES mini project. The project covers data understanding, descriptive statistics, visualizations, probability and Bayes' theorem, inferential statistics, linear algebra and PCA, and insight generation.

## Dataset

*Student Performance* (P. Cortez and A. Silva, 2008), UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/320/student+performance

- `data/student-mat.csv`: Mathematics, 395 students
- `data/student-por.csv`: Portuguese, 649 students
- The notebook stacks both files into 1,044 records and adds a `subject` column. About 382 students appear in both files.
- Grades G1, G2 and G3 use a 0 to 20 scale. A student passes with G3 >= 10.

## Main findings

- 78% of records pass. Portuguese (85%) is easier than Mathematics (67%).
- Past failures are the strongest risk factor: 85% pass with none, 45% with one or more.
- Passing the first exam (G1) raises the pass probability from 78% to 95% (Bayes' theorem).
- PCA: PC1 (21.8%) is an academic performance axis. 11 components are needed for 90% of the variance.

## Repository contents

| Path | Description |
|---|---|
| `University_Examination_Result_Analysis.ipynb` | Main notebook with all outputs |
| `University_Examination_Result_Analysis_Report.pdf` | Project report |
| `University_Examination_Result_Analysis.pptx` | Presentation |
| `EXPLANATION.md` | Detailed explanation of the code |
| `modules/` | User-defined modules (see below) |
| `data/` | Dataset files and column description |
| `figures/` | Saved charts used in the report and slides |
| `build_notebook.py`, `make_figures.py`, `make_ppt.py`, `make_pdf.py` | Scripts that regenerate the notebook, figures, slides and report |

### Modules

| Module | Purpose |
|---|---|
| `data_loader.py` | Load and stack files, derive columns, classify variables |
| `descriptive_stats.py` | Central tendency, dispersion, five-number summary, IQR outliers |
| `visualization.py` | All plots |
| `probability_analysis.py` | Basic, conditional and Bayes probability |
| `inferential_stats.py` | Confidence intervals, t / z / chi-square tests, ANOVA |
| `linear_algebra_pca.py` | Matrices, covariance, eigen decomposition, PCA |

## How to run

```bash
pip install -r requirements.txt
jupyter notebook University_Examination_Result_Analysis.ipynb
```

Run Jupyter from the repository root so the notebook can find `modules/` and `data/`. To rebuild the other files:

```bash
python build_notebook.py   # then execute the notebook
python make_figures.py
python make_ppt.py
python make_pdf.py
```

## Requirements

Python 3.10 or newer. Packages are listed in `requirements.txt`.
=======
# UniversityAnalysisPes
University Examination Result Analysis project
>>>>>>> e6a65cfeb5b366f26ef2748ae10f70c128a6d491
