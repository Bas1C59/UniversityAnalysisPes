"""linear_algebra_pca.py
Matrix representation, covariance/correlation from first principles, eigen
decomposition and PCA (Step 6: Linear Algebra Component).
"""
import numpy as np
import pandas as pd


def to_matrix(df, cols):
    """Represent the selected columns as an n x p NumPy matrix."""
    return df[cols].to_numpy(dtype=float)


def mean_center(X):
    """Subtract each column mean so every column has mean 0."""
    return X - X.mean(axis=0)


def standardize(X):
    """Mean-center and divide by the sample standard deviation (z-scores)."""
    return mean_center(X) / X.std(axis=0, ddof=1)


def covariance_matrix(X):
    """Sample covariance C = Xc^T Xc / (n - 1), where Xc is mean-centered X."""
    Xc = mean_center(X)
    return Xc.T @ Xc / (X.shape[0] - 1)


def correlation_matrix(X):
    """Correlation R = D^-1 C D^-1 with D = diag(standard deviations)."""
    C = covariance_matrix(X)
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def eigen_decomposition(M):
    """Eigenvalues (descending) and matching eigenvectors (columns) of symmetric M."""
    values, vectors = np.linalg.eigh(M)
    order = np.argsort(values)[::-1]
    return values[order], vectors[:, order]


def explained_variance(eigenvalues):
    """Fraction of total variance carried by each component."""
    return eigenvalues / eigenvalues.sum()


def select_components(eigenvalues, threshold=0.90):
    """Smallest number of components whose cumulative variance reaches threshold."""
    cum = np.cumsum(explained_variance(eigenvalues))
    return int(np.searchsorted(cum, threshold) + 1)


def kaiser_components(eigenvalues):
    """Number of components with eigenvalue > 1 (Kaiser rule, for standardized data)."""
    return int((eigenvalues > 1).sum())


def pca_scores(X_standardized, eigenvectors, k):
    """Project data on the first k eigenvectors: scores = Z @ V_k."""
    return X_standardized @ eigenvectors[:, :k]


def loadings_table(eigenvectors, feature_names, k=3):
    """Weights of each original variable on the first k components."""
    return pd.DataFrame(eigenvectors[:, :k], index=feature_names,
                        columns=[f"PC{i + 1}" for i in range(k)]).round(3)


def check_against_numpy(X):
    """Confirm our covariance/correlation match NumPy's built-in functions."""
    return (np.allclose(covariance_matrix(X), np.cov(X, rowvar=False)),
            np.allclose(correlation_matrix(X), np.corrcoef(X, rowvar=False)))
