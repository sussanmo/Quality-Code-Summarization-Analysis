"""Reconstruct token fixation events from the annotated gaze samples."""

import numpy as np
import pandas as pd


def original_token_events(gaze, participant):
    """Reconstruct the published event state machine, including its EOF rule.

    The producer does not close an unfinished fixation at the end of the file.
    Participants below 300 were downsampled before events were detected.
    """
    gaze = gaze.iloc[::2].reset_index(drop=True) if int(participant) < 300 else gaze.reset_index(drop=True)
    if gaze.empty:
        raise ValueError(f"{participant}: empty gaze file")
    start = gaze.columns.get_loc("geometry") + 1
    end = gaze.columns.get_loc("code")
    if start >= end:
        raise ValueError("Invalid token AOI boundaries")
    tokens = gaze.columns[start:end]
    if not tokens.is_unique:
        raise ValueError("Duplicate token AOI labels")
    hits = gaze.loc[:, tokens].eq(1).to_numpy()
    fixation = gaze["fixation"].to_numpy()
    timestamps = pd.to_numeric(gaze["system_timestamp"], errors="raise").to_numpy(dtype=float) / 1e6
    if not np.isfinite(timestamps).all():
        raise ValueError("Missing or non-finite gaze timestamps")
    counts = np.zeros(len(tokens), dtype=int)
    durations = [[] for _ in tokens]
    previous, fixating, aoi_flag, elapsed = -1, False, False, 0.0
    for i, row in enumerate(hits):
        active = np.flatnonzero(row)
        if not len(active):
            if fixating and aoi_flag:
                counts[previous] += 1
                durations[previous].append(elapsed)
            elapsed, fixating, aoi_flag = 0.0, False, False
            continue
        current = int(active[0])
        if fixation[i] != "Fixation" and fixating:
            if aoi_flag and current == previous:
                counts[previous] += 1
                durations[previous].append(elapsed)
                elapsed, fixating, aoi_flag = 0.0, False, False
                continue
            if not aoi_flag or current != previous:
                fixating = False
        elif fixation[i] != "Fixation" and not fixating:
            aoi_flag, elapsed = False, 0.0
        elif fixation[i] == "Fixation" and fixating:
            if aoi_flag and previous == current:
                elapsed += timestamps[i] - timestamps[i - 1]
            elif aoi_flag and previous != current:
                counts[previous] += 1
                durations[previous].append(elapsed)
                elapsed, aoi_flag, previous = 0.0, False, current
            elif not aoi_flag and previous == current:
                aoi_flag = True
            else:
                previous = current
        elif fixation[i] == "Fixation" and not fixating:
            fixating, previous = True, current
            elapsed += timestamps[i] - timestamps[i - 1]
    means = [float(np.mean(values)) if values else 0.0 for values in durations]
    return pd.Series(counts, index=tokens), pd.Series(means, index=tokens)
