"""data_loader.py
Functions for loading the examination dataset, deriving result columns and
understanding the structure/type of every variable (Step 1: Data Understanding).
"""
import pandas as pd

# Variables that are categorical but have a natural order (ordinal).
ORDINAL_COLUMNS = [
    "Medu", "Fedu", "traveltime", "studytime", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health",
]


def load_dataset(path, sep=";"):
    """Read the CSV file and return it as a DataFrame."""
    df = pd.read_csv(path, sep=sep)
    # G1 and G2 are stored as quoted text in the source file; force numeric.
    for col in ("G1", "G2", "G3"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_combined(paths_by_subject, sep=";"):
    """Load several files, tag each with a 'subject' column and stack them.
    paths_by_subject: dict such as {"Mathematics": "a.csv", "Portuguese": "b.csv"}."""
    frames = []
    for subject, path in paths_by_subject.items():
        part = load_dataset(path, sep)
        part["subject"] = subject
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def add_derived_columns(df, pass_mark=10):
    """Return a copy of df with 'result' (Pass/Fail), 'grade_band' and 'avg_prev'
    columns added. Grades are on a 0-20 scale, 10 is the pass mark."""
    out = df.copy()
    out["result"] = (out["G3"] >= pass_mark).map({True: "Pass", False: "Fail"})
    bins = [-1, 9, 11, 13, 15, 20]
    labels = ["Fail (0-9)", "Sufficient (10-11)", "Satisfactory (12-13)",
              "Good (14-15)", "Excellent (16-20)"]
    out["grade_band"] = pd.cut(out["G3"], bins=bins, labels=labels)
    out["avg_prev"] = (out["G1"] + out["G2"]) / 2
    return out


def classify_variables(df, ordinal_cols=None, discrete_max_unique=30):
    """Split columns into continuous, discrete, nominal and ordinal groups."""
    ordinal_cols = ORDINAL_COLUMNS if ordinal_cols is None else ordinal_cols
    groups = {"discrete numerical": [], "continuous numerical": [],
              "ordinal categorical": [], "nominal categorical": []}
    for col in df.columns:
        if col in ordinal_cols:
            groups["ordinal categorical"].append(col)
        elif pd.api.types.is_numeric_dtype(df[col]):
            # Ages, absences and grades are whole numbers -> discrete counts.
            if (df[col] % 1 == 0).all() and df[col].nunique() <= discrete_max_unique:
                groups["discrete numerical"].append(col)
            else:
                groups["continuous numerical"].append(col)
        else:
            groups["nominal categorical"].append(col)
    return groups


def data_overview(df):
    """Return basic facts: observations, variables, missing values, duplicates."""
    return {
        "observations (rows)": df.shape[0],
        "variables (columns)": df.shape[1],
        "missing values": int(df.isna().sum().sum()),
        "duplicate rows": int(df.duplicated().sum()),
        "numeric columns": int(df.select_dtypes("number").shape[1]),
        "non-numeric columns": int(df.select_dtypes(exclude="number").shape[1]),
    }


def variable_summary(df):
    """Table with dtype, number of unique values and an example for each column."""
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "unique values": df.nunique(),
        "example": df.iloc[0],
    })
