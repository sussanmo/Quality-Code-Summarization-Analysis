"""Reconstruct task-level features from gaze rows and original token mappings."""

import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from process_fixation_data import original_token_events
from preparation_outputs import save_or_verify
from semantic_switches import SEMANTIC_CATEGORIES, get_root_category

PACKAGE = Path(__file__).resolve().parents[1]
DATA = PACKAGE / "data"
RAW = DATA / "raw_data"
KEYS = ["Participant", "Method"]
INVALID_RATINGS = {
    ("133", "saveSetting_46026508"),
    ("139", "createCacheFile_50995324"),
}


def method_key(method):
    return re.sub(r"_\d+$", "", str(method).strip())


def load_ratings():
    with (DATA / "ratings" / "Revised_Ratings.pkl").open("rb") as file:
        source = pickle.load(file)
    rows = []
    for participant, methods in source.items():
        for method, values in methods.items():
            accuracy, missing, unnecessary, readability = (float(values[i]) for i in range(4))
            rows.append({
                "Participant": str(participant), "Method": method,
                "Accuracy": accuracy, "MissingInformation": missing,
                "UnnecessaryInformation": unnecessary, "Readability": readability,
                "AggregateQuality": accuracy + readability - missing - unnecessary,
            })
    ratings = pd.DataFrame(rows)
    if len(ratings) != 744 or ratings.duplicated(KEYS).any():
        raise ValueError("Unexpected rating roster")
    return ratings


def selected_aoi_sequence(frame):
    hits = frame.eq(1).to_numpy()
    active = hits.any(axis=1)
    return frame.columns.to_numpy()[np.argmax(hits[active], axis=1)]


def reported_switch_count(sequence):
    return int(len(sequence) > 0) + int(np.count_nonzero(sequence[1:] != sequence[:-1]))


def extract_available_gaze(ratings):
    with (RAW / "abstract_code_parts.pkl").open("rb") as file:
        mapping = pickle.load(file)
    if not isinstance(mapping, dict):
        raise ValueError("Semantic mapping is not a method-keyed dictionary")

    token_rows, switch_rows, semantic_rows, availability = [], [], [], {}
    missing_gaze = []
    for row in ratings.itertuples(index=False):
        participant, rating_method = row.Participant, row.Method
        method = method_key(rating_method)
        path = RAW / "annotated_gaze_data" / participant / "annotated_gaze" / f"{participant}_gaze_writing_{method}.csv"
        if not path.is_file():
            missing_gaze.append((participant, rating_method))
            continue
        if method not in mapping:
            raise ValueError(f"{participant}/{rating_method}: missing semantic mapping")
        gaze = pd.read_csv(path, low_memory=False)
        fc, fd = original_token_events(gaze, participant)
        geometry, code = gaze.columns.get_loc("geometry"), gaze.columns.get_loc("code")
        if list(gaze.columns[-2:]) != ["code", "participant_summary"]:
            raise ValueError(f"{participant}/{rating_method}: unexpected code-summary columns")
        token_sequence = selected_aoi_sequence(gaze.iloc[:, 16:-2])
        semantic_sequence = selected_aoi_sequence(gaze.iloc[:, geometry + 1:code])
        code_sequence = selected_aoi_sequence(gaze.iloc[:, -2:])
        if not np.array_equal(token_sequence, semantic_sequence):
            raise ValueError(f"{participant}/{rating_method}: token AOI slices select different sequences")
        token_count = reported_switch_count(token_sequence)
        code_count = reported_switch_count(code_sequence)
        categories = []
        for token in semantic_sequence:
            category = get_root_category(token)
            mapped = mapping[method].get(token)
            if category is None and mapped:
                category = get_root_category(mapped[0])
            categories.append(category)
        departures = {category: 0 for category in SEMANTIC_CATEGORIES}
        for previous, current in zip(categories, categories[1:]):
            if previous is not None and current is not None and previous != current:
                departures[previous] += 1
        recognized = sum(category is not None for category in categories)
        token_rows.extend({
            "Participant": participant, "Method": rating_method, "Token": token,
            "FixationCount": int(fc[token]), "MeanFixationDuration": float(fd[token]),
        } for token in fc.index)
        switch_rows.append({
            "Participant": participant, "Method": rating_method,
            "TokenSwitches": token_count, "CodeSummarySwitches": code_count,
            "RecognizedSemanticAOIs": recognized,
        })
        for category in SEMANTIC_CATEGORIES:
            tokens = [token for token in fc.index if category in mapping[method].get(token, [])]
            method_category = (method, category)
            if method_category in availability and availability[method_category] != len(tokens):
                raise ValueError(f"{method}/{category}: inconsistent token availability")
            availability[method_category] = len(tokens)
            category_fc = int(fc.loc[tokens].sum()) if tokens else np.nan
            category_fd = (
                float((fc.loc[tokens] * fd.loc[tokens]).sum() / category_fc)
                if tokens and category_fc else (0.0 if tokens else np.nan)
            )
            semantic_rows.append({
                "Participant": participant, "Method": rating_method, "Category": category,
                "CategoryPresent": bool(tokens), "AvailableTokens": len(tokens),
                "FixationCount": category_fc, "MeanFixationDuration": category_fd,
                "SemanticDepartures": departures[category],
            })
    tokens = pd.DataFrame(token_rows)
    switches = pd.DataFrame(switch_rows)
    semantic = pd.DataFrame(semantic_rows)
    availability_table = pd.DataFrame([
        {"MethodKey": method, "Category": category, "CategoryPresent": count > 0, "AvailableTokens": count}
        for (method, category), count in sorted(availability.items())
    ])
    if switches.duplicated(KEYS).any() or tokens.duplicated(KEYS + ["Token"]).any():
        raise ValueError("Duplicate reconstructed gaze or token keys")
    return tokens, switches, semantic, availability_table, missing_gaze


def construct_cohort(ratings, tokens, switches, semantic, excluded):
    excluded_keys = {(str(row["Participant"]), row["Method"]) for row in excluded}
    roster_keys = set(map(tuple, ratings[KEYS].to_numpy()))
    if not excluded_keys <= roster_keys or not INVALID_RATINGS <= roster_keys - excluded_keys:
        raise ValueError("Exclusion keys do not match the rating roster")
    retained = ratings.loc[~ratings[KEYS].apply(tuple, axis=1).isin(excluded_keys | INVALID_RATINGS)].copy()
    if (len(retained), retained.Participant.nunique(), retained.Method.nunique()) != (629, 27, 67):
        raise ValueError("Unexpected retained cohort")
    retained_keys = retained[KEYS]
    tokens = tokens.merge(retained_keys, on=KEYS, how="inner", validate="many_to_one")
    switches = switches.merge(retained_keys, on=KEYS, how="inner", validate="one_to_one")
    semantic = semantic.merge(retained_keys, on=KEYS, how="inner", validate="many_to_one")
    if len(switches) != 629 or not switches.RecognizedSemanticAOIs.gt(0).all():
        raise ValueError("Missing or unrecognized gaze sequence in retained cohort")
    totals = tokens.assign(weighted=tokens.FixationCount * tokens.MeanFixationDuration).groupby(KEYS, as_index=False).agg(
        FixationCount=("FixationCount", "sum"), AvailableTokens=("Token", "size"), weighted=("weighted", "sum"))
    totals["MeanFixationDuration"] = np.where(
        totals.FixationCount.gt(0), totals.weighted / totals.FixationCount.replace(0, np.nan), 0.0)
    totals = totals.drop(columns="weighted")
    cohort = retained.merge(totals, on=KEYS, validate="one_to_one").merge(
        switches.drop(columns="RecognizedSemanticAOIs"), on=KEYS, validate="one_to_one")
    for source, suffix in [("FixationCount", "FC"), ("MeanFixationDuration", "MeanFD")]:
        wide = semantic.pivot(index=KEYS, columns="Category", values=source)
        wide.columns = [f"{category}_{suffix}" for category in wide.columns]
        cohort = cohort.merge(wide.reset_index(), on=KEYS, validate="one_to_one")
    wide_switches = semantic.pivot(index=KEYS, columns="Category", values="SemanticDepartures")
    wide_switches.columns = ["AttentionSwitch_" + re.sub(r"[^a-zA-Z0-9]+", "", c) for c in wide_switches.columns]
    cohort = cohort.merge(wide_switches.reset_index(), on=KEYS, validate="one_to_one")
    if cohort.FixationCount.eq(0).sum() != 14:
        raise ValueError("Expected 14 zero-total-FC observations")
    return cohort.sort_values(KEYS).reset_index(drop=True), tokens, switches, semantic


def validate_cohort(cohort, reference_path):
    reference = pd.read_csv(reference_path, dtype={"Participant": str, "Method": str})
    actual = cohort.set_index(KEYS).sort_index()
    expected = reference.set_index(KEYS).sort_index()
    if not actual.index.equals(expected.index):
        raise ValueError("Reconstructed cohort keys differ from reference")
    columns = ["Accuracy", "MissingInformation", "UnnecessaryInformation", "Readability",
               "AggregateQuality", "FixationCount", "MeanFixationDuration"]
    columns += [c for c in expected if c.endswith(("_FC", "_MeanFD")) and not c.startswith(("Legacy",))]
    columns += [c for c in expected if c.startswith("AttentionSwitch_")]
    for column in columns:
        if column not in actual:
            raise ValueError(f"Missing reconstructed column: {column}")
        if not np.allclose(actual[column].to_numpy(float), expected[column].to_numpy(float),
                           rtol=1e-8, atol=1e-10, equal_nan=True):
            differences = ~np.isclose(actual[column].to_numpy(float), expected[column].to_numpy(float),
                                      rtol=1e-8, atol=1e-10, equal_nan=True)
            raise ValueError(f"{column}: {int(differences.sum())} values differ from reference")
    return len(columns)


def validate_token_and_switch_sources(tokens, switches):
    source_tokens = 0
    keyed = tokens.assign(MethodKey=tokens.Method.map(method_key))
    for method, group in keyed.groupby("MethodKey", sort=True):
        counts = pd.read_csv(RAW / "fixation_counts_writing" / f"{method}_fc.csv", dtype={"pid": str}).set_index("pid")
        durations = pd.read_csv(RAW / "fixation_duration_writing" / f"{method}_fd.csv", dtype={"pid": str}).set_index("pid")
        if counts.index.has_duplicates or durations.index.has_duplicates:
            raise ValueError(f"{method}: duplicate participant in token reference")
        for participant, participant_tokens in group.groupby("Participant", sort=True):
            names = participant_tokens.Token.tolist()
            stored_tokens = counts.columns.drop(["code", "participant_summary"], errors="ignore")
            if set(names) != set(stored_tokens) or set(durations.columns) != set(counts.columns):
                raise ValueError(f"{participant}/{method}: token reference headers differ")
            stored_fc = pd.to_numeric(counts.loc[participant, names], errors="raise").to_numpy(float)
            stored_fd = pd.to_numeric(durations.loc[participant, names], errors="raise").to_numpy(float)
            if not np.array_equal(participant_tokens.FixationCount.to_numpy(), stored_fc):
                raise ValueError(f"{participant}/{method}: token counts differ")
            if not np.allclose(participant_tokens.MeanFixationDuration.to_numpy(), stored_fd, rtol=1e-8, atol=1e-10):
                raise ValueError(f"{participant}/{method}: token durations differ")
            source_tokens += len(names)
    original = pd.read_csv(DATA / "preprocessing_data/attention_switches/attentionSwitchesCategoryAllParticipant.csv",
                           dtype={"Participant": str, "Method": str})
    original["MethodKey"] = original.Method.map(method_key)
    if original.duplicated(["Participant", "MethodKey"]).any():
        raise ValueError("Duplicate original switch reference keys")
    reconstructed = switches.assign(MethodKey=switches.Method.map(method_key))
    joined = reconstructed.merge(
        original[["Participant", "MethodKey", "AttentionSwitch_Token", "AttentionSwitch_CodetoSummary"]],
        on=["Participant", "MethodKey"], how="left", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Missing overall switch reference")
    if not np.array_equal(joined.TokenSwitches.to_numpy(), joined.AttentionSwitch_Token.to_numpy()):
        raise ValueError("Token-switch counts differ from reference")
    if not np.array_equal(joined.CodeSummarySwitches.to_numpy(), joined.AttentionSwitch_CodetoSummary.to_numpy()):
        raise ValueError("Code-summary switch counts differ from reference")
    return source_tokens


def write_outputs(destination, ratings, cohort, tokens, switches, semantic, availability):
    destination = Path(destination)
    methods = set(cohort.Method.map(method_key))
    with (RAW / "abstract_code_parts.pkl").open("rb") as file:
        mapping = pickle.load(file)
    semantic_tokens = []
    for row in tokens.itertuples(index=False):
        for category in mapping[method_key(row.Method)].get(row.Token, []):
            semantic_tokens.append({
                "Participant": row.Participant, "Method": row.Method,
                "Category": category, "Token": row.Token,
                "FixationCount": row.FixationCount,
                "MeanFixationDuration": row.MeanFixationDuration,
            })
    semantic_tokens = pd.DataFrame(semantic_tokens)
    if semantic_tokens.duplicated(KEYS + ["Category", "Token"]).any():
        raise ValueError("Duplicate semantic token assignments")
    outputs = {
        "summary_quality.csv": ratings,
        "token_fixation_counts.csv": tokens[KEYS + ["Token", "FixationCount"]],
        "token_fixation_durations.csv": tokens[KEYS + ["Token", "MeanFixationDuration"]],
        "token_switches.csv": switches[KEYS + ["TokenSwitches"]],
        "code_summary_switches.csv": switches[KEYS + ["CodeSummarySwitches"]],
        "semantic_token_fixations.csv": semantic_tokens,
        "semantic_fixation_counts.csv": semantic[KEYS + ["Category", "CategoryPresent", "FixationCount"]],
        "semantic_fixation_durations.csv": semantic[KEYS + ["Category", "CategoryPresent", "MeanFixationDuration"]],
        "semantic_switches.csv": semantic[KEYS + ["Category", "SemanticDepartures"]],
        "semantic_availability.csv": availability.loc[availability.MethodKey.isin(methods)],
        "analysis_cohort.csv": cohort,
    }
    save_or_verify({destination / name: frame.to_csv(index=False).encode("utf-8")
                    for name, frame in outputs.items()})
    return {name: len(frame) for name, frame in outputs.items()}
