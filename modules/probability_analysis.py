"""probability_analysis.py
Basic, conditional and Bayes probability (Step 4: Probability Analysis).
Events are passed as boolean Series (one True/False per student).
"""
import pandas as pd


def basic_probability(event):
    """P(A) = number of students where A is True / total students."""
    return float(event.mean())


def joint_probability(event_a, event_b):
    """P(A and B)."""
    return float((event_a & event_b).mean())


def conditional_probability(event_a, given_b):
    """P(A | B) = P(A and B) / P(B), computed directly from the data."""
    p_b = basic_probability(given_b)
    if p_b == 0:
        raise ValueError("P(B) is zero, conditional probability undefined.")
    return joint_probability(event_a, given_b) / p_b


def bayes_theorem(p_a, p_b_given_a, p_b):
    """P(A | B) = P(B | A) * P(A) / P(B)."""
    return p_b_given_a * p_a / p_b


def total_probability(p_b_given_a, p_a, p_b_given_not_a):
    """P(B) = P(B|A)P(A) + P(B|not A)P(not A)."""
    return p_b_given_a * p_a + p_b_given_not_a * (1 - p_a)


def probability_table(events):
    """Table of P(event) for a dict {name: boolean Series}."""
    return pd.Series({name: basic_probability(e) for name, e in events.items()},
                     name="probability").round(4).to_frame()


def conditional_table(df, target_event, group_col):
    """P(target_event | group_col = value) for every value of group_col."""
    return (df.groupby(group_col)[[]].size().to_frame("students")
            .join(target_event.groupby(df[group_col]).mean().rename("P(event | group)")).round(4))


def independence_check(event_a, event_b, tol=0.01):
    """Compare P(A and B) with P(A)P(B); returns the three numbers and a verdict."""
    p_a, p_b = basic_probability(event_a), basic_probability(event_b)
    p_ab = joint_probability(event_a, event_b)
    return {"P(A)": p_a, "P(B)": p_b, "P(A and B)": p_ab, "P(A)P(B)": p_a * p_b,
            "independent (approx.)": abs(p_ab - p_a * p_b) < tol}
