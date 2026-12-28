"""Checks on made-up calls, so the competition data isn't needed."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tempe.data import CLASSES, RARE, clean  # noqa: E402
from tempe.encoding import SMOOTH, add_encodings, lift_table  # noqa: E402
from tempe.features import DAY, HOUR, MONTH, PastCalls, build, record_timing  # noqa: E402
from tempe.models import K, log_ratio  # noqa: E402


@pytest.fixture(scope="module")
def raw():
    rng = np.random.default_rng(0)
    n = 400
    time = pd.Timestamp("2024-03-01 07:00") + pd.to_timedelta(np.sort(rng.integers(0, 20 * DAY, n)), unit="s")
    code = rng.choice(["418T", "487R", "929", "INVEST"], n)
    return pd.DataFrame({
        "PrimaryKey": [f"TE2024{k:05d}" for k in range(n)],
        "OccurrenceDatetime": time.strftime("%Y/%m/%d %H:%M:%S+00"),
        "OccurrenceHour": (time - pd.Timedelta(hours=7)).hour.astype(str),
        "InitialCaseType": code, "InitialCaseTypeTrans": code, "InitialCaseTypeGroup": "Other",
        "HowReceived": rng.choice(["9", "T", "S"], n), "CallReceivedGroup": "Community Generated",
        "Zone": "20", "Grid": rng.choice(["1601", "1706"], n), "ReportBeat": "20", "ReportDistrict": "S",
        "CharacterArea": "Alameda", "PostalCode": "85282", "CensusTractID": "4013319403",
        "Latitude": np.where(rng.random(n) < .1, None, rng.choice([33.4067, 33.3926, 33.4], n).astype(str)),
        "Longitude": "-111.9061",
    })


def test_past_calls_only_look_back():
    t = np.array([0, 10, 20, HOUR + 15, 40 * DAY])
    past = PastCalls(t)
    one_key = np.zeros(5, int)
    assert past.count(one_key, HOUR).tolist() == [0, 1, 2, 1, 0]
    assert past.since(one_key).tolist() == [MONTH, 10, 10, HOUR - 5, MONTH]
    assert past.count(np.arange(5), HOUR).tolist() == [0] * 5


def test_features_do_not_use_later_calls(raw):
    """Cutting off the end of the log must not change the features of earlier calls."""
    whole, _ = build(clean(raw))
    part, _ = build(clean(raw.iloc[:300]))
    for group in ("activity", "followup"):
        for name, values in whole[group].items():
            np.testing.assert_allclose(np.asarray(values)[:300], np.asarray(part[group][name]), err_msg=name)


def test_filled_in_locations_are_not_repeat_calls(raw):
    calls = clean(raw)
    assert calls.lat.notna().all() and calls.no_location.any()
    groups, _ = build(calls)
    assert (np.asarray(groups["activity"]["spot_30d"])[calls.no_location] == 0).all()


def test_times_are_local(raw):
    calls = clean(raw)
    assert (calls.time.dt.hour == calls.hour).all()


def test_record_timing():
    # case 2 was opened before its logged time; case 4 was typed in after the fact
    seconds, number = np.array([0, 100, 60, 200, 150]), np.array([1, 2, 3, 4, 5])
    early, late, _ = record_timing(seconds, number, np.full(5, 2024), reach=4)
    assert early.tolist() == [0, 40, 0, 50, 0]
    assert late.tolist() == [0, 0, 40, 0, 50]


def test_encodings_never_see_their_own_label():
    # every key is unique, so the other folds know nothing about it and the lift must be 0
    n = 200
    y = np.random.default_rng(1).integers(0, K, n)
    rows = np.arange(n)
    X, _ = add_encodings(pd.DataFrame({"a": rows}), {"id": rows}, y, rows, rows[:5])
    assert np.allclose(X.filter(like="te_id"), 0, atol=1e-5)


def test_lift_is_shrunk_for_small_keys():
    y = np.r_[np.full(500, 1), np.full(500, 2), 1, np.full(1000, 1)]
    key = np.r_[np.zeros(1000, int), 1, np.full(1000, 2)]
    lift = lift_table(key, y, 3)[:, 1]
    assert 0 < lift[1] < lift[2]  # one call says less than a thousand
    assert lift[1] < 1 / SMOOTH


def test_log_ratio_picks_the_rare_class_when_it_should():
    prior = np.array([.9, .08, .02])
    p = np.array([[.6, .2, .2]])  # class 2 is unlikely, but ten times likelier than usual
    assert p.argmax() == 0 and log_ratio(p, prior).argmax() == 2


def test_classes():
    assert CLASSES[RARE] == 6
