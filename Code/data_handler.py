import os
import sys
import numpy as np
import pandas as pd


def get_base_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def fix_label_text(series):
    """Fixes broken CIC-IDS2017 encoding characters like ''."""
    return (
        series.astype(str)
        .str.strip()
        .str.replace("\ufffd", "-", regex=False)
        .str.replace("–", "-", regex=False)
        .str.replace("  ", " ", regex=False)
    )


def load_multiple_csvs(file_paths):
    """Loads multiple CSV files, strips column names, and tags each row with its Source_Day."""
    dfs = []
    file_stats = []
    for path in file_paths:
        fname = os.path.basename(path)
        df = pd.read_csv(path, low_memory=False, encoding="latin1")
        df.columns = df.columns.str.strip()

        # Tag day name from filename (e.g., Friday-WorkingHours -> Friday)
        day_tag = "Unknown"
        for d in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"):
            if d.lower() in fname.lower():
                day_tag = d
                break
        df["_Source_Day"] = day_tag

        file_stats.append({"file": fname, "rows": len(df), "cols": len(df.columns) - 1, "day": day_tag})
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)
    return combined, file_stats


def clean_data(df, missing_strategy="Drop Rows", remove_duplicates=True, label_col="Label"):
    """
    Proposal-compliant Leakage-Aware Cleaning Pipeline:
    1. Fix label encoding issues.
    2. Drop identifier / leakage columns (Flow ID, IPs, Timestamp).
    3. Convert features to numeric, replace ±inf with NaN, handle missing values.
    4. Drop constant columns (nunique <= 1).
    5. Remove exact duplicate rows.
    """
    initial_rows = len(df)
    work = df.copy()
    work.columns = work.columns.str.strip()

    if label_col in work.columns:
        work[label_col] = fix_label_text(work[label_col])

    # 1. Leakage Audit: drop identifiers
    leak_cols_lower = {
        "flow id", "source ip", "src ip", "destination ip", "dst ip",
        "timestamp", "unnamed: 0"
    }
    dropped_leak = [c for c in work.columns if c.strip().lower() in leak_cols_lower]
    work.drop(columns=dropped_leak, inplace=True, errors="ignore")

    # 2. Numeric coercion & ±inf -> NaN
    protected = {label_col, "_Source_Day"}
    feat_cols = [c for c in work.columns if c not in protected]
    for c in feat_cols:
        work[c] = pd.to_numeric(work[c], errors="coerce")

    work[feat_cols] = work[feat_cols].replace([np.inf, -np.inf], np.nan)
    nulls_or_inf = int(work[feat_cols].isna().sum().sum())

    if missing_strategy == "Drop Rows":
        work.dropna(subset=feat_cols, inplace=True)
    elif missing_strategy == "Impute with Median":
        medians = work[feat_cols].median()
        work[feat_cols] = work[feat_cols].fillna(medians).fillna(0.0)
    else:
        means = work[feat_cols].mean()
        work[feat_cols] = work[feat_cols].fillna(means).fillna(0.0)

    # 3. Drop constant columns (zero variance)
    constant_cols = [c for c in feat_cols if work[c].nunique(dropna=True) <= 1]
    work.drop(columns=constant_cols, inplace=True, errors="ignore")

    # 4. Remove exact duplicate rows (ignoring _Source_Day)
    dups_removed = 0
    if remove_duplicates:
        subset_cols = [c for c in work.columns if c != "_Source_Day"]
        before_dup = len(work)
        work.drop_duplicates(subset=subset_cols, inplace=True)
        dups_removed = before_dup - len(work)

    work.reset_index(drop=True, inplace=True)
    final_rows = len(work)

    quality_score = round((final_rows / initial_rows * 100.0), 2) if initial_rows > 0 else 0.0

    # 5. Build Label Map (Native counts)
    label_map = {}
    if label_col in work.columns:
        label_map = work[label_col].value_counts().to_dict()

    log = {
        "initial_rows": initial_rows,
        "final_rows": final_rows,
        "duplicates_removed": dups_removed,
        "nulls_or_inf_handled": nulls_or_inf,
        "dropped_leak_cols": dropped_leak,
        "dropped_constant_cols": constant_cols,
        "data_quality_score": quality_score,
    }
    return work, log, label_map


def save_cleaned_data(cleaned_df, log, label_map, folder_name="clean_csv", filename="updated.csv"):
    out_dir = os.path.join(get_base_dir(), folder_name)
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, filename)
    cleaned_df.to_csv(csv_path, index=False)

    # Save Cleaning Log TXT (Proposal Deliverable)
    log_path = os.path.join(out_dir, "cleaning_log.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("=== ML-IDS Cleaning & Leakage Audit Log ===\n")
        f.write(f"Initial Rows: {log['initial_rows']:,}\n")
        f.write(f"Final Cleaned Rows: {log['final_rows']:,}\n")
        f.write(f"Duplicates Removed: {log['duplicates_removed']:,}\n")
        f.write(f"Nulls / Inf Handled: {log['nulls_or_inf_handled']:,}\n")
        f.write(f"Dropped Leakage Columns: {log['dropped_leak_cols']}\n")
        f.write(f"Dropped Constant Columns ({len(log['dropped_constant_cols'])}): {log['dropped_constant_cols']}\n")
        f.write(f"Data Quality Score: {log['data_quality_score']}%\n")

    # Save Label Map CSV (Proposal Deliverable)
    if label_map:
        lm_path = os.path.join(out_dir, "label_map.csv")
        pd.DataFrame(list(label_map.items()), columns=["Native_Label", "Cleaned_Count"]).to_csv(lm_path, index=False)