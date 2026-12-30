"""Fixed archive logic. All timestamps belong to one admission."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import resample
from scipy.spatial.distance import pdist, squareform

FS = 100
BEAT_RESAMPLE = 80


def confirmed_alerts(sa: pd.DataFrame) -> pd.DataFrame:
    """Alerts the clinician labelled "Change Ablett score" at recorded grade 4."""
    return sa[(sa["possible_reason"] == "Change Ablett score") & (sa["current_ablett"] == 4)]


def ablett4_transition(sa: pd.DataFrame) -> pd.Timestamp:
    """The subject's Ablett 4 transition: the first confirmed alert."""
    return confirmed_alerts(sa)["alert_dt"].min()


def dismissed_alerts(sa: pd.DataFrame) -> pd.DataFrame:
    """Alerts labelled "False Alert" or "No Idea" at recorded grade 3, within 6 h before the Ablett 4 transition."""
    ab4_dt = ablett4_transition(sa)
    pre = sa[(sa["possible_reason"].isin(["False Alert", "No Idea"])) & (sa["current_ablett"] == 3)].copy()
    pre["h"] = (ab4_dt - pre["alert_dt"]).dt.total_seconds() / 3600
    return pre[(pre["h"] > 0) & (pre["h"] <= 6)]


def false_positive_alerts(sa: pd.DataFrame) -> pd.DataFrame:
    """Labelled alerts at recorded grade 3 more than 6 h from the Ablett 4 transition.

    Progression ("Change Ablett score") and noise labels (any label containing "noise") are excluded.
    """
    ab4_dt = ablett4_transition(sa)
    exclude_reasons = {"Change Ablett score", "Noised data"}
    for reason in sa["possible_reason"].dropna().unique():
        if "noised" in reason.lower() or "noise" in reason.lower():
            exclude_reasons.add(reason)
    labelled = sa[
        (~sa["possible_reason"].isin(exclude_reasons)) & (sa["current_ablett"] == 3) & (sa["possible_reason"].notna())
    ].copy()
    labelled["h_abs"] = ((labelled["alert_dt"] - ab4_dt).dt.total_seconds() / 3600).abs()
    return labelled[labelled["h_abs"] > 6]


def strata(log):
    sa = log[log.kind == "alert"]
    stable = log[(log.kind == "stable") & (log.current_ablett == 3)]
    gap = pd.Timedelta(seconds=300)
    retained = [k for k, dt in stable.alert_dt.items() if (abs(sa.alert_dt - dt) >= gap).all()]
    return [list(f(sa).sort_index().index)
            for f in (confirmed_alerts, dismissed_alerts, false_positive_alerts)] + [sorted(retained)]


class Archive:
    def __init__(self, records):
        self.records = records
        self.cache = {}

    def window_median_beat(self, target_dt):
        if target_dt in self.cache:
            return self.cache[target_dt]
        sig, peaks = self.records[target_dt]
        if len(peaks) < 4:
            return None
        beats = []
        for i in range(len(peaks) - 1):
            beat = sig[peaks[i] : peaks[i + 1]]
            if len(beat) < 20 or len(beat) > 200:
                continue
            bmin, bmax = beat.min(), beat.max()
            if bmax <= bmin:
                continue
            beats.append(resample((beat - bmin) / (bmax - bmin), BEAT_RESAMPLE))
        if len(beats) < 3:
            return None
        self.cache[target_dt] = np.median(np.array(beats), axis=0)
        return self.cache[target_dt]

    def medoid_window(self, times):
        """The medoid of the windows that yield a median beat (correlation distance), and how many did.

        With a single usable window that window is returned; with none, ``(None, 0)``.
        """
        entries = []
        for dt in times:
            beat = self.window_median_beat(dt)
            if beat is not None:
                entries.append((dt, beat))
        if not entries:
            return None, 0
        if len(entries) == 1:
            return entries[0][0], 1
        if any(not np.isfinite(b).all() or np.std(b) <= 1e-10 for _, b in entries):
            raise ValueError("degenerate review morphology")
        dists = squareform(pdist(np.array([beat for _, beat in entries]), metric="correlation"))
        return entries[int(np.argmin(dists.sum(axis=1)))][0], len(entries)

    def middle_beat(self, dt):
        sig, peaks = self.records[dt]
        mid = len(peaks) // 2
        beat = sig[peaks[mid] : peaks[mid + 1]]
        if len(beat) < 20:
            raise ValueError("short cycle")

        bmin, bmax = beat.min(), beat.max()
        if bmax > bmin:
            beat = (beat - bmin) / (bmax - bmin)

        t_ms = np.arange(len(beat)) / FS * 1000
        hr = 60.0 / (len(beat) / FS)
        return t_ms, beat, hr
