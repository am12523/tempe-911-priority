"""Load the competition files and clean up times and locations."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("TEMPE_DATA", ROOT / "data"))

CLASSES = np.array([1, 2, 3, 4, 5, 6, 9])  # 7, 8 and 0 never appear
RARE = 5                                   # position of priority 6 in CLASSES

# Tempe coded about 35,000 calls from the first half of 2022 as priority 0, and those are
# missing from the competition files. What's left of that period isn't a fair sample.
CLEAN_FROM = pd.Timestamp("2022-06-07")


def load():
    """Train and test rows in one frame, plus the labels for the training part."""
    train = pd.read_csv(DATA / "train.csv", dtype=str)
    test = pd.read_csv(DATA / "test.csv", dtype=str)
    y = np.searchsorted(CLASSES, train.Priority.astype(float).astype(int))
    calls = pd.concat([train.drop(columns="Priority"), test], ignore_index=True)
    return clean(calls), y


def clean(calls):
    calls = calls.apply(lambda s: s.str.strip())

    # Timestamps are UTC and Arizona has no daylight saving.
    calls["time"] = pd.to_datetime(calls.OccurrenceDatetime, utc=True, format="mixed").dt.tz_localize(None) - pd.Timedelta(hours=7)
    calls["time"] = calls.time.ffill().bfill()
    calls["hour"] = pd.to_numeric(calls.OccurrenceHour).fillna(calls.time.dt.hour)
    calls["code"] = calls.InitialCaseType.fillna("NONE").str.upper()
    calls["how"] = calls.HowReceived.fillna("NA").str.upper()
    calls["case_number"] = pd.to_numeric(calls.PrimaryKey.str[6:], errors="coerce").fillna(0).astype("int64")

    lat, lon = pd.to_numeric(calls.Latitude, errors="coerce"), pd.to_numeric(calls.Longitude, errors="coerce")
    outside = ~(lat.between(33.2, 33.6) & lon.between(-112.2, -111.7))
    calls["lat"], calls["lon"] = lat.mask(outside), lon.mask(outside)
    calls["no_location"] = calls.lat.isna()

    # About a fifth of 2022-2023 rows have no coordinates, but almost none in 2024-2025. Filling
    # them from the patrol grid keeps "missing" from becoming a clue that vanishes in the test year.
    for area in ("Grid", "Zone"):
        area = calls[area].fillna("NA")
        for c in ("lat", "lon"):
            calls[c] = calls[c].fillna(calls[c].groupby(area).transform("median"))
    calls["lat"], calls["lon"] = calls.lat.fillna(calls.lat.median()), calls.lon.fillna(calls.lon.median())
    return calls
