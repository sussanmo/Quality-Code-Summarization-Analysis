"""Metric-availability exclusion construction, copied from the original audit.

Returns records in memory; does not overwrite the historical exclusion file.
"""
from collections import Counter
from pathlib import Path
import csv
import re

DATA = Path(__file__).resolve().parents[2] / "replication_package" / "data"
FIXATION_DIRECTORY = DATA / "preprocessing_data/fixation"
SWITCH_DIRECTORY = DATA / "preprocessing_data/attention_switches"
ABSTRACT_FIXATION_DURATION_DIRECTORY = DATA / "raw_data/abstract_fixation_duration_writing"


def participant_key(value):
    return re.sub(r"\.0$", "", str(value).strip())


def method_key(value):
    return re.sub(r"_\d+$", "", str(value).strip())


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"{path} has no header.")
        return reader.fieldnames, list(reader)


def keyed_rows(path):
    fieldnames, rows = read_csv(path)
    if not {"Participant", "Method"}.issubset(fieldnames):
        raise ValueError(f"{path} must contain Participant and Method columns.")

    keyed = {}
    for row in rows:
        key = (participant_key(row["Participant"]), method_key(row["Method"]))
        if key in keyed:
            raise ValueError(f"Duplicate normalized Participant × Method key {key} in {path}.")
        keyed[key] = row
    return keyed


def abstract_duration_status(method, participant, file_cache):
    method_name = method_key(method)
    path = ABSTRACT_FIXATION_DURATION_DIRECTORY / f"{method_name}.csv"
    if not path.is_file():
        return path.name, "method_file_not_found"

    if method_name not in file_cache:
        fields, rows = read_csv(path)
        participant_column = next(
            (
                column
                for column in fields
                if column.strip().casefold() in {"pid", "participant", "participant_id"}
            ),
            None,
        )
        if participant_column is None:
            raise ValueError(f"{path} has no participant identifier column.")

        participant_rows = {}
        for row in rows:
            key = participant_key(row[participant_column])
            if key in participant_rows:
                raise ValueError(f"Duplicate participant {key} in {path}.")
            participant_rows[key] = row
        metric_columns = [column for column in fields if column != participant_column]
        file_cache[method_name] = (participant_rows, metric_columns)

    participant_rows, metric_columns = file_cache[method_name]
    key = participant_key(participant)
    if key not in participant_rows:
        return path.name, "participant_row_not_found"
    if not any(
        (participant_rows[key].get(column) or "").strip()
        for column in metric_columns
    ):
        return path.name, "participant_row_has_no_metric_values"
    return path.name, "available"


def generate_exclusions(roster_path):
    roster_fields, roster = read_csv(roster_path)
    required_roster_fields = {
        "Participant",
        "Method",
        "AggregateQuality",
    }
    if not required_roster_fields.issubset(roster_fields):
        raise ValueError(f"{roster_path} must contain {sorted(required_roster_fields)}.")

    fixation_count = keyed_rows(FIXATION_DIRECTORY / "FixationCount.csv")
    fixation_duration = keyed_rows(FIXATION_DIRECTORY / "FixationDuration.csv")
    switch_fields, switch_rows = read_csv(
        SWITCH_DIRECTORY / "attentionSwitchesSemanticCategoryAllEligible.csv"
    )
    if not {"Participant", "Method", "GazeStatus"}.issubset(switch_fields):
        raise ValueError(
            "The semantic switch file must contain Participant, Method, and GazeStatus."
        )

    switch_status = {}
    for row in switch_rows:
        exact_key = (participant_key(row["Participant"]), row["Method"].strip())
        if exact_key in switch_status:
            raise ValueError(f"Duplicate exact key {exact_key} in semantic switch file.")
        switch_status[exact_key] = row["GazeStatus"].strip()

    normalized_keys = [
        (participant_key(row["Participant"]), method_key(row["Method"]))
        for row in roster
    ]
    roster_key_counts = Counter(normalized_keys)
    seen_exact_keys = set()
    exclusions = []
    abstract_duration_cache = {}
    abstract_duration_status_counts = Counter()

    for row, key in zip(roster, normalized_keys):
        exact_key = (participant_key(row["Participant"]), row["Method"].strip())
        if exact_key in seen_exact_keys:
            raise ValueError(f"Duplicate exact roster key {exact_key} in {roster_path}.")
        seen_exact_keys.add(exact_key)

        missing_sources = []
        reasons = []
        abstract_duration_file, abstract_duration_state = abstract_duration_status(
            row["Method"],
            row["Participant"],
            abstract_duration_cache,
        )
        abstract_duration_status_counts[abstract_duration_state] += 1
        if roster_key_counts[key] > 1:
            missing_sources.append(
                "FixationCount.csv (ambiguous key); FixationDuration.csv (ambiguous key)"
            )
            reasons.append(
                "The roster has multiple method IDs that normalize to the same "
                "Participant × Method key, so fixation values cannot be assigned uniquely."
            )
        else:
            if key not in fixation_count:
                missing_sources.append("FixationCount.csv")
                reasons.append("No matching Participant × Method row in FixationCount.csv.")
            if key not in fixation_duration:
                missing_sources.append("FixationDuration.csv")
                reasons.append("No matching Participant × Method row in FixationDuration.csv.")

        if abstract_duration_state != "available":
            missing_sources.append(
                f"abstract_fixation_duration_writing/{abstract_duration_file}"
            )
            reasons.append(
                f"Abstract fixation-duration status is {abstract_duration_state}."
            )

        status = switch_status.get(exact_key)
        if status != "processed":
            missing_sources.append("attentionSwitchesSemanticCategoryAllEligible.csv")
            if status is None:
                reasons.append("No matching exact Participant × Method row in the semantic switch file.")
            else:
                reasons.append(f"Semantic switch status is {status!r}, not 'processed'.")

        if missing_sources:
            exclusions.append(
                {
                    "Participant": row["Participant"],
                    "Method": row["Method"],
                    "AggregateQuality": row["AggregateQuality"],
                    "AbstractFixationDurationFile": abstract_duration_file,
                    "AbstractFixationDurationStatus": abstract_duration_state,
                    "MissingMetricSources": "; ".join(missing_sources),
                    "ExclusionReason": " ".join(reasons),
                }
            )

    return exclusions, abstract_duration_status_counts
