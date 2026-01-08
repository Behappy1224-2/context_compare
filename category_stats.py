import os
import re
import pandas as pd

def normalize_category(x) -> str:
    s = "" if x is None else str(x)
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s if s else "(空值)"

def write_category_stats_from_cases_df(
    cases_df: pd.DataFrame,
    out_dir: str,
    category_col: str = "變異類型",
    out_name: str = "category_stats.xlsx",
) -> str:
    if category_col not in cases_df.columns:
        raise ValueError(f"Missing column '{category_col}' in cases_df")

    cats = cases_df[category_col].map(normalize_category)
    stats = (
        cats.value_counts(dropna=False)
        .reset_index()
        .rename(columns={"index": "變異類型", category_col: "count"})
    )

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, out_name)
    stats.to_excel(out_path, index=False)
    return out_path
