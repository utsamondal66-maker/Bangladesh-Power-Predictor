"""
data_cleaning.py
----------------
Step 1 of the project: turn the raw electricity CSV into a clean, gap-free
daily table with, for every region, one demand column and one load-shedding column.

Run on its own to see a cleaning report:
    python data_cleaning.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "electricity.csv"
FUTURE_HOLIDAYS_PATH = BASE_DIR / "dataset" / "future_holidays.csv"

REGIONS = [
    "Dhaka", "Chattogram", "Rajshahi", "Mymensingh", "Sylhet",
    "Barishal", "Rangpur", "Cumilla", "Khulna",
]
DEMAND_COLS = {r: f"{r}_demand" for r in REGIONS}
# Load shedding = demand that could not be supplied (MW). The raw file calls it "<Region>_load".
SHED_COLS = {r: f"{r}_shed" for r in REGIONS}



def load_raw(path=DATA_PATH):
    """Read the CSV and parse the Date column."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Electricity dataset not found at: {path}. "
            "Please check the dataset folder and filename."
        )

    df = pd.read_csv(path, parse_dates=["Date"])

    return df



def clean_data(path=DATA_PATH, verbose=False):
    """
    Returns
    -------
    clean : DataFrame indexed by a continuous daily DatetimeIndex with
            - the nine <Region>_demand columns (MW, gaps filled)
            - the nine <Region>_shed columns (MW of load shedding, gaps filled)
            - holiday_cat   (0 none, 1 national day, 2 religious festival, 3 Ramadan)
            - imputed       (True when the day's demand values were filled in)
    report : dict with counts of what was fixed (shown in the README / console)
    """
    
    raw = load_raw(path)

    # Check whether Date column exists
    if "Date" not in raw.columns:
        raise ValueError(
            "Dataset must contain a 'Date' column."
        )

    report = {"raw_rows": len(raw)}


    # 1. Sort, drop duplicate dates (keep the last record for a date)
    raw = raw.sort_values("Date")
    report["duplicate_dates_removed"] = int(raw["Date"].duplicated().sum())
    raw = raw.drop_duplicates("Date", keep="last").set_index("Date")

    # 2. Keep only what we need
    cols = list(DEMAND_COLS.values()) + [f"{r}_load" for r in REGIONS] + ["Holiday_cat"]
    df = raw[cols].copy()
    # Load shedding: the raw column is "<Region>_load" (demand minus supply, in MW)
    df = df.rename(columns={f"{r}_load": SHED_COLS[r] for r in REGIONS})
    shed = df[list(SHED_COLS.values())]
    report["negative_shedding_set_to_zero"] = int((shed < 0).sum().sum())
    df[shed.columns] = shed.clip(lower=0)

    # 3. A demand of 0 or less is impossible for a whole region -> treat as missing
    demand = df[list(DEMAND_COLS.values())]
    bad = (demand <= 0)
    report["non_positive_values_set_missing"] = int(bad.sum().sum())
    df[demand.columns] = demand.mask(bad)

    # 4. Build a complete daily calendar so missing dates become visible rows
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="D")
    report["missing_dates_added"] = int(len(full_index.difference(df.index)))
    df = df.reindex(full_index)
    df.index.name = "date"

    # 5. Remember which days we are about to fill
    imputed = df[list(DEMAND_COLS.values()) + list(SHED_COLS.values())].isna().any(axis=1)
    report["days_imputed"] = int(imputed.sum())
    report["longest_gap_days"] = _longest_gap(imputed)

    # 6. Fill demand gaps. Short gaps: linear interpolation between the days
    #    on either side. (Longest gap in this dataset is 6 days.)
    #    Load shedding is filled the same way and flagged in `imputed`.
    fill_cols = list(DEMAND_COLS.values()) + list(SHED_COLS.values())
    df[fill_cols] = df[fill_cols].interpolate(method="time", limit_direction="both")
    df[list(SHED_COLS.values())] = df[list(SHED_COLS.values())].clip(lower=0)

    # 7. Holiday category: unknown days are assumed to be ordinary days
    df["holiday_cat"] = df.pop("Holiday_cat").fillna(0).astype(int)
    df["imputed"] = imputed

    # 8. Flag (do NOT remove) suspicious one-day spikes/dips.
    #    Many are real (Eid, Victory Day, Fridays), so we only report them.
    report["unusual_days_flagged"] = int(_count_outliers(df["Dhaka_demand"]))

    report["clean_rows"] = len(df)
    report["start"] = str(df.index.min().date())
    report["end"] = str(df.index.max().date())

    if verbose:
        print("Cleaning report")
        for k, v in report.items():
            print(f"  {k:34s} {v}")
    return df, report


def _longest_gap(mask):
    longest = run = 0
    for flag in mask.to_numpy():
        run = run + 1 if flag else 0
        longest = max(longest, run)
    return longest


def _count_outliers(series, window=29, z=4.0):
    """Days far from the local median (robust z-score using MAD)."""
    med = series.rolling(window, center=True, min_periods=7).median()
    resid = series - med
    mad = resid.abs().rolling(window, center=True, min_periods=7).median() * 1.4826
    return ((resid.abs() / mad.replace(0, np.nan)) > z).sum()


def load_future_holidays(path=FUTURE_HOLIDAYS_PATH):
    """Optional user-editable file of upcoming holidays: date, holiday_cat."""
    if Path(path).exists():
        fh = pd.read_csv(path, parse_dates=["date"])
        return fh.set_index("date")["holiday_cat"].astype(int).to_dict()
    return {}


if __name__ == "__main__":
    data, rep = clean_data(verbose=True)
    print("\nLast 3 rows:")
    print(data.tail(3)[["Dhaka_demand", "Khulna_demand", "holiday_cat", "imputed"]])
