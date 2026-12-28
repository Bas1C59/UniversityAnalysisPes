"""descriptive_stats.py
Central tendency, dispersion, five-number summary and IQR outlier detection
(Step 2: Descriptive Statistical Analysis).
"""
import pandas as pd


def central_tendency(df, cols):
    """Mean, median and mode of each column in cols."""
    return pd.DataFrame({
        "mean": df[cols].mean(),
        "median": df[cols].median(),
        "mode": df[cols].mode().iloc[0],
    }).round(3)


def dispersion(df, cols):
    """Variance, standard deviation, range and IQR of each column in cols."""
    q1 = df[cols].quantile(0.25)
    q3 = df[cols].quantile(0.75)
    return pd.DataFrame({
        "variance": df[cols].var(),
        "std dev": df[cols].std(),
        "range": df[cols].max() - df[cols].min(),
        "IQR": q3 - q1,
    }).round(3)


def five_number_summary(df, cols):
    """Min, Q1, median, Q3, max of each column in cols."""
    return pd.DataFrame({
        "min": df[cols].min(),
        "Q1": df[cols].quantile(0.25),
        "median": df[cols].median(),
        "Q3": df[cols].quantile(0.75),
        "max": df[cols].max(),
    })


def iqr_bounds(series, k=1.5):
    """Return (Q1, Q3, IQR, lower fence, upper fence) for a numeric series."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1, q3, iqr, q1 - k * iqr, q3 + k * iqr


def detect_outliers(df, col, k=1.5):
    """Return the rows of df whose value in col lies outside the IQR fences."""
    _, _, _, low, high = iqr_bounds(df[col], k)
    return df[(df[col] < low) | (df[col] > high)]


def outlier_report(df, cols, k=1.5):
    """Table of fences and outlier counts for every column in cols."""
    rows = []
    for col in cols:
        q1, q3, iqr, low, high = iqr_bounds(df[col], k)
        n_out = len(detect_outliers(df, col, k))
        rows.append({"variable": col, "Q1": q1, "Q3": q3, "IQR": iqr,
                     "lower fence": low, "upper fence": high,
                     "outliers": n_out,
                     "% outliers": round(100 * n_out / len(df), 2)})
    return pd.DataFrame(rows).set_index("variable")
