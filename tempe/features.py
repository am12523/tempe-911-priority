"""Turns the call log into model inputs.

Counts and gaps only look at earlier calls, and never at those calls' priorities. A call-taker
can see a location's history on screen, so they'd have this too. The exception is the `entry`
group, which also reads the timestamps of the next few cases. A live system couldn't do that.
"""

from pathlib import Path

import holidays
import numpy as np
import pandas as pd

HOUR, DAY = 3600, 86400
MONTH = 30 * DAY
CATEGORICAL = ["code", "code_trans", "code_group", "how", "call_group", "zone", "grid", "beat", "district", "area",
               "zip", "tract", "suffix", "prev_code", "prev_how"]
SITES = pd.read_csv(Path(__file__).with_name("sites.csv"))


def ids(s):
    """Integer codes for a column of strings."""
    return pd.factorize(pd.Series(s).fillna("NA").astype(str), sort=True)[0].astype("int32")


class PastCalls:
    """Counts and gaps between calls that share a key (a location, a call code, ...)."""

    def __init__(self, seconds):
        self.t = seconds
        self.stride = 10**10  # larger than the number of seconds covered, so keys never mix

    def count(self, key, window):
        """Calls with the same key in the last `window` seconds."""
        k = key.astype("int64") * self.stride + self.t + self.stride // 10
        s = np.sort(k)
        return np.searchsorted(s, k, "left") - np.searchsorted(s, k - window, "left")

    def since(self, key):
        """Seconds since the last call with the same key, capped at 30 days."""
        k = key.astype("int64") * self.stride + self.t
        s = np.sort(k)
        j = np.searchsorted(s, k, "left") - 1
        prev = np.where(j >= 0, s[j.clip(0)], -1)
        same = (j >= 0) & (prev // self.stride == key)
        return np.where(same, np.minimum(k - prev, MONTH), MONTH)


def build(calls):
    """Returns {group name: {column: values}} and the keys used for target encoding."""
    c, time = calls, calls.time
    seconds = time.to_numpy().astype("datetime64[s]").astype("int64")
    t = seconds - seconds.min()
    past = PastCalls(t)
    hour = c.hour
    dow, doy = time.dt.dayofweek, time.dt.dayofyear
    clock = hour + time.dt.minute / 60

    # --- what the call-taker enters
    # Codes are a number and a suffix, like 418T. Z is strongly tied to priority 5 and R to 3.
    suffix = c.code.str.extract(r"^\d+([A-Z]*)$")[0]
    base = {
        "code": ids(c.code), "code_trans": ids(c.InitialCaseTypeTrans), "code_group": ids(c.InitialCaseTypeGroup),
        "how": ids(c.how), "call_group": ids(c.CallReceivedGroup), "zone": ids(c.Zone), "grid": ids(c.Grid),
        "beat": ids(c.ReportBeat), "district": ids(c.ReportDistrict), "area": ids(c.CharacterArea),
        "zip": ids(c.PostalCode), "tract": ids(c.CensusTractID),
        "code_num": pd.to_numeric(c.code.str.extract(r"^(\d+)")[0]), "suffix": ids(suffix),
        "ends_Z": suffix.fillna("").str.endswith("Z").astype(int), "ends_R": suffix.fillna("").str.endswith("R").astype(int),
        "lat": c.lat, "lon": c.lon, "hour": hour,
        "hr_sin": np.sin(2 * np.pi * clock / 24), "hr_cos": np.cos(2 * np.pi * clock / 24),
        "minute": time.dt.minute, "dow": dow, "month": time.dt.month, "doy": doy, "days": t / DAY,
    }

    # --- calendar and daylight
    dates = time.to_numpy().astype("datetime64[D]").astype(int)
    off = np.sort(pd.to_datetime(sorted(holidays.US(subdiv="AZ", years=range(2021, 2027)))).to_numpy().astype("datetime64[D]").astype(int))
    nxt = np.searchsorted(off, dates).clip(1, len(off) - 1)
    is_holiday = np.isin(dates, off)
    winter_break = (time.dt.month == 12) & (time.dt.day > 21)
    school = (dow < 5) & hour.between(7, 16) & ~is_holiday & ~time.dt.month.isin([6, 7]) & ~winter_break
    tilt = np.radians(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
    sun = np.radians(15 * (clock - 12.46))
    tempe = np.radians(33.4)
    calendar = {
        "holiday": is_holiday.astype(int),
        "days_to_hol": np.minimum(off[nxt] - dates, 30), "days_from_hol": np.minimum(dates - off[nxt - 1], 30),
        "school_hours": school.astype(int),
        "bar_night": ((dow.isin([3, 4, 5]) & (hour >= 21)) | (dow.isin([4, 5, 6]) & (hour < 3))).astype(int),
        "sun_elev": np.degrees(np.arcsin(np.sin(tempe) * np.sin(tilt) + np.cos(tempe) * np.cos(tilt) * np.cos(sun))),
    }

    # --- how busy things are
    spot = ids(c.lat.round(4).astype(str) + "_" + c.lon.round(4).astype(str))  # about 10 meters
    # rows whose location was filled in must not look like repeat calls to one address
    spot = np.where(c.no_location, spot.max() + 1 + np.arange(len(c)), spot)
    spot_text = pd.Series(spot).astype(str)
    spot_code = ids(spot_text + "_" + pd.Series(base["code"]).astype(str))
    city = np.zeros(len(c), int)
    activity = {
        "city_1h": past.count(city, HOUR), "city_24h": past.count(city, DAY),
        "grid_1h": past.count(base["grid"], HOUR), "grid_7d": past.count(base["grid"], 7 * DAY),
        "spot_24h": past.count(spot, DAY), "spot_30d": past.count(spot, MONTH), "spot_since": np.log1p(past.since(spot)),
        "code_24h": past.count(base["code"], DAY), "code_30d": past.count(base["code"], MONTH),
        "spotcode_24h": past.count(spot_code, DAY), "spotcode_since": np.log1p(past.since(spot_code)),
    }

    # --- is this a follow-up? Priority 6 often comes hours after another call to the same place.
    family = c.code.str.extract(r"^(\d+|[A-Z]+)")[0].fillna(c.code)  # 487R, 487Z and 487 are one family
    keys = {
        "spot": spot, "fam": ids(spot_text + "_" + family),
        "trans": ids(spot_text + "_" + c.InitialCaseTypeTrans.fillna("NA")), "code": spot_code,
        "gridcode": ids(c.Grid.fillna("NA") + "_" + c.code),
    }
    followup = {}
    for name, key in keys.items():
        if name not in ("spot", "code"):  # already in activity
            followup[f"fu_{name}_since"] = np.log1p(past.since(key))
        for h in (4, 12, 72):
            followup[f"fu_{name}_{h}h"] = past.count(key, h * HOUR)

    order = np.lexsort((t, spot))

    def nth_previous(values, n):
        """Value from the n-th previous call at the same spot, or -1."""
        v = np.asarray(values)[order]
        out = np.full(len(v), -1, dtype=v.dtype)
        out[n:] = np.where(spot[order][n:] == spot[order][:-n], v[:-n], -1)
        back = np.empty_like(out)
        back[order] = out
        return back

    prev_t, prev2_t = nth_previous(t, 1), nth_previous(t, 2)
    recent = (prev_t >= 0) & (t - prev_t < 3 * DAY)
    prev_code = nth_previous(base["code"], 1)
    followup |= {
        "prev_code": (np.where(recent, prev_code, -1) + 1).astype("int32"),
        "prev_how": (np.where(recent, nth_previous(base["how"], 1), -1) + 1).astype("int32"),
        "prev_same_code": np.where(recent, (prev_code == base["code"]) + 1, 0),
        "since_2nd_last": np.log1p(np.where(prev2_t >= 0, t - prev2_t, MONTH).clip(0, MONTH)),
    }

    # --- was the record typed in on the spot, or opened early or entered late?
    # Case numbers are handed out in order, but timestamps say when the call came in.
    early, late, lag = record_timing(seconds, c.case_number.to_numpy(), time.dt.year.to_numpy())
    entry = {"en_early": np.log1p(early.clip(0, 7200)), "en_late": np.log1p(late.clip(0, 7200)), "en_lag5": lag}

    # --- distance to schools, hospitals and police stations
    km = np.hypot((c.lat.to_numpy()[:, None] - SITES.lat.to_numpy()) * 111.0,
                  (c.lon.to_numpy()[:, None] - SITES.lon.to_numpy()) * 92.7)
    near = np.where(km.min(axis=1) < 0.15, km.argmin(axis=1), -1)
    kind = pd.Series(np.where(near >= 0, SITES.kind.to_numpy()[near], "none"))
    at_school = kind.isin(["high", "middle", "elem"])
    sites = {f"km_{k}": np.minimum(km[:, SITES.kind == k].min(axis=1), 5) for k in ("police", "hospital", "high", "middle", "elem")}
    sites |= {"at_school": at_school.astype(int), "at_school_hours": (at_school & school).astype(int)}

    groups = {"base": base, "calendar": calendar, "activity": activity, "followup": followup, "entry": entry, "sites": sites}

    # --- combinations worth averaging the target over (see encoding.py)
    hours_since = lambda key: np.digitize(past.since(key) / HOUR, [.25, 1, 2, 4, 8, 16, 30, 72, 168])
    since_spot, since_family = hours_since(spot), hours_since(keys["fam"])
    timing = np.digitize(early, [1, 15, 60, 180, 600]) * 10 + np.digitize(late, [1, 15, 60, 120, 240, 600])
    text = lambda x: pd.Series(np.asarray(x)).astype(str)
    encode = {
        "entry": text(timing) + "|" + c.how, "entry_code": text(timing) + "|" + c.code,
        "fu": text(since_family * 100 + since_spot) + "|" + c.how, "fu_code": c.code + "|" + text(since_family),
        "code": c.code, "code_how": c.code + "|" + c.how, "spot": spot_text,
        "code_hour": c.code + "|" + text((hour // 3).astype(int)), "code_grid": c.code + "|" + c.Grid.fillna("NA"),
        "how_site": c.how + "|" + kind + "|" + text(school.astype(int)), "site": text(near), "code_site": c.code + "|" + kind,
        "how_school": c.how + "|" + text(school.astype(int)) + "|" + c.InitialCaseTypeGroup.fillna("NA"),
    }
    return groups, {name: pd.factorize(v)[0] for name, v in encode.items()}


def record_timing(seconds, case_number, year, reach=15):
    """Compare each timestamp with those of the 15 cases numbered just before and after it.

    early: a later-numbered case has an earlier timestamp, so this record was opened ahead of its time
    late:  a lower-numbered case has a later timestamp, so this one was entered after the fact
    lag:   seconds after the median of the five previous cases
    """
    early, late, lag = np.zeros(len(seconds)), np.zeros(len(seconds)), np.zeros(len(seconds))
    for y in np.unique(year):
        rows = np.where(year == y)[0]
        rows = rows[np.argsort(case_number[rows], kind="stable")]
        t = seconds[rows]
        after = np.column_stack([np.r_[t[j:], np.full(j, 2**60)] for j in range(1, reach + 1)])
        before = np.column_stack([np.r_[np.full(j, t[0]), t[:-j]] for j in range(1, reach + 1)])
        early[rows] = np.maximum(t - after.min(axis=1), 0)
        late[rows] = np.maximum(before.max(axis=1) - t, 0)
        lag[rows] = np.clip(t - np.median(before[:, :5], axis=1), -3600, 7200)
    return early, late, lag
