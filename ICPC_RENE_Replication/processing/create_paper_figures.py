"""Create the three requested main-paper figures from final CSV outputs."""

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "03_programmer_level_analysis" / "figures"
TASK_PATH = ROOT / "01_data_preparation" / "outputs" / "analysis_cohort.csv"
QUALITY_PATH = ROOT / "01_data_preparation" / "results" / "participant_level_dataset.csv"
CORRELATION_PATH = ROOT / "03_programmer_level_analysis" / "results" / "semantic_predictor_correlations.csv"
COEFFICIENT_PATH = ROOT / "03_programmer_level_analysis" / "results" / "coefficients.csv"

CATEGORIES = [
    "Function/Method Declaration",
    "Conditional Statement",
    "Parameter",
    "Variable Declaration",
    "Argument",
    "Loop",
    "Method Call",
    "Conditional Block",
]
LABELS = [
    "Method Decl.",
    "Conditional Stmt.",
    "Parameter",
    "Variable Decl.",
    "Argument",
    "Loop",
    "Method Call",
    "Conditional Block",
]
CORRELATION_LABELS = [
    "Method decl.",
    "Cond. stmt.",
    "Parameter",
    "Variable decl.",
    "Argument",
    "Loop",
    "Method call",
    "Cond. block",
]
MODELS = [
    ("Semantic Fixation Count", "(a) Semantic Fixation Count"),
    ("Semantic Fixation Duration", "(b) Semantic Fixation Duration"),
    ("Semantic Attention Switches", "(c) Semantic Attention Switches"),
]
DPI = 300
MODEL_COLORS = {
    "Semantic Fixation Count": "#3F6F8C",       # academic blue
    "Semantic Fixation Duration": "#80658A",    # muted plum
    "Semantic Attention Switches": "#4F8178",   # muted teal
}

CORRELATION_CMAP = LinearSegmentedColormap.from_list(
    "academic_diverging",
    [
        "#315F78",  # negative: deep slate blue
        "#8FB3C3",  # soft blue
        "#F7F5F0",  # warm neutral center
        "#D9A097",  # muted rose
        "#A6534A",  # positive: restrained terracotta
    ],
)


def _read_sources():
    task = pd.read_csv(TASK_PATH, dtype={"Participant": str, "Method": str})
    quality = pd.read_csv(QUALITY_PATH, dtype={"Participant": str})
    correlations = pd.read_csv(CORRELATION_PATH)
    coefficients = pd.read_csv(COEFFICIENT_PATH)

    if len(task) != 629 or task.duplicated(["Participant", "Method"]).any():
        raise ValueError("Expected 629 unique participant-method task observations.")
    if task["AggregateQuality"].isna().any() or not np.isfinite(task["AggregateQuality"]).all():
        raise ValueError("Task-level quality data contain missing or non-finite values.")
    if len(quality) != 27 or quality["Participant"].nunique() != 27:
        raise ValueError("Expected one final quality value for each of 27 participants.")
    if quality["AggregateQuality_Mean"].isna().any():
        raise ValueError("Participant quality data contain missing values.")
    task_means = task.groupby("Participant")["AggregateQuality"].mean().sort_index()
    participant_means = quality.set_index("Participant")["AggregateQuality_Mean"].sort_index()
    if not task_means.index.equals(participant_means.index) or not np.allclose(
        task_means.to_numpy(), participant_means.to_numpy(), rtol=1e-8, atol=1e-10
    ):
        raise ValueError("Participant means do not match the final task-level dataset.")

    expected_models = [name for name, _ in MODELS]
    if correlations.groupby("Model").size().to_dict() != {name: 64 for name in expected_models}:
        raise ValueError("Expected a complete 8-by-8 correlation matrix for each semantic model.")
    for model in expected_models:
        frame = correlations.loc[correlations["Model"].eq(model)]
        if set(frame["Category1"]) != set(CATEGORIES) or set(frame["Category2"]) != set(CATEGORIES):
            raise ValueError(f"{model}: semantic correlation categories do not match.")
        if frame.duplicated(["Category1", "Category2"]).any():
            raise ValueError(f"{model}: duplicate correlation cells.")

    coefficients = coefficients.loc[
        coefficients["Model"].isin(expected_models) & coefficients["Predictor"].ne("Intercept")
    ].copy()
    if coefficients.groupby("Model").size().to_dict() != {name: 8 for name in expected_models}:
        raise ValueError("Expected eight non-intercept coefficients for each semantic model.")
    if not np.isfinite(coefficients[["StandardizedEstimate", "CI_Lower", "CI_Upper"]]).all().all():
        raise ValueError("Semantic regression estimates or confidence intervals are non-finite.")
    if not (coefficients["CI_Lower"].le(0) & coefficients["CI_Upper"].ge(0)).all():
        raise ValueError("At least one semantic coefficient confidence interval excludes zero.")
    return task, quality, correlations, coefficients


def _save(fig, stem, *, tight=False):
    FIGURES.mkdir(parents=True, exist_ok=True)
    timestamp = datetime(2000, 1, 1, tzinfo=timezone.utc)
    png = BytesIO()
    pdf = BytesIO()
    bbox = "tight" if tight else None
    fig.savefig(png, format="png", dpi=DPI, facecolor="white", bbox_inches=bbox)
    fig.savefig(
        pdf,
        format="pdf",
        facecolor="white",
        bbox_inches=bbox,
        metadata={"CreationDate": timestamp, "ModDate": timestamp},
    )
    plt.close(fig)
    outputs = {
        FIGURES / f"{stem}.png": png.getvalue(),
        FIGURES / f"{stem}.pdf": pdf.getvalue(),
    }
    for path, content in outputs.items():
        existed = path.exists()
        path.write_bytes(content)
        print(f"{'Updated' if existed else 'Created'} {path}")


def _quality_figure(quality):
    ordered = quality.sort_values("AggregateQuality_Mean", kind="stable").reset_index(drop=True)
    values = ordered["AggregateQuality_Mean"].to_numpy()
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    fig, ax = plt.subplots(figsize=(3.35, 4.8), layout="constrained")
    y = np.arange(len(ordered))
    ax.scatter(values, y, s=23, color="#719EAA", edgecolor="#405D68", linewidth=0.45, zorder=3)
    ax.axvline(mean, color="#777777", linewidth=1, linestyle=(0, (3, 2)), zorder=1)
    ax.set_yticks(y, ordered["Participant"])
    ax.tick_params(axis="y", labelsize=7, length=0, pad=2)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel("Mean AggregateQuality", fontsize=8)
    ax.set_ylabel("Participant (sorted)", fontsize=8)
    ax.set_title("Programmer-level comprehension quality", fontsize=9, pad=7)
    ax.text(
        0.02,
        0.98,
        f"N = {len(ordered)}   M = {mean:.2f}   SD = {sd:.2f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
        color="#444444",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
    )
    ax.grid(axis="x", color="#dddddd", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlim(min(values.min() - 0.35, mean - 0.35), max(values.max() + 0.35, mean + 0.35))
    _save(fig, "paper_programmer_quality")
    return values, mean, sd


def _quality_boxplot(task, quality):
    participant_means = quality.set_index("Participant")["AggregateQuality_Mean"]
    order = participant_means.sort_values(kind="stable").index.tolist()
    labels = {
        participant_id: f"P{index}"
        for index, participant_id in enumerate(order, start=1)
    }
    positions = np.arange(1, len(order) + 1)
    observations = [
        task.loc[task["Participant"].eq(participant_id), "AggregateQuality"].to_numpy(float)
        for participant_id in order
    ]
    if any(len(values) == 0 for values in observations):
        raise ValueError("At least one programmer has no task-level quality observations.")

    fig, ax = plt.subplots(figsize=(7.1, 7.0), layout="constrained")
    boxes = ax.boxplot(
        observations,
        positions=positions,
        orientation="horizontal",
        widths=0.56,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#5D6264", "linewidth": 1.05},
        whiskerprops={"color": "#54747A", "linewidth": 0.9},
        capprops={"color": "#54747A", "linewidth": 0.9},
        boxprops={"edgecolor": "#54747A", "linewidth": 0.8},
    )
    for box in boxes["boxes"]:
        box.set_facecolor("#B7CDD2")
        box.set_alpha(0.9)

    rng = np.random.default_rng(20261216)
    for position, participant_id, values in zip(positions, order, observations):
        ax.scatter(
            values,
            position + rng.uniform(-0.15, 0.15, size=len(values)),
            s=9,
            color="#68757A",
            alpha=0.38,
            linewidths=0,
            zorder=2,
        )
        ax.scatter(
            participant_means.loc[participant_id],
            position,
            marker="D",
            s=34,
            facecolor="#315F78",
            edgecolor="white",
            linewidth=0.8,
            zorder=4,
        )

    ax.set_yticks(positions, [labels[participant_id] for participant_id in order])
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelsize=12, length=0, pad=4)
    ax.tick_params(axis="x", labelsize=13)
    ax.set_xlabel("Comprehension quality (AggregateQuality)", fontsize=14)
    ax.set_ylabel("Programmer", fontsize=14)
    ax.set_xlim(
        float(task["AggregateQuality"].min()) - 0.35,
        float(task["AggregateQuality"].max()) + 0.35,
    )
    ax.set_ylim(len(order) + 0.6, 0.4)
    ax.grid(axis="x", color="#E5E8E7", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(
        handles=[
            Line2D(
                [], [], color="#68757A", marker="o", linestyle="none",
                markersize=6, alpha=0.55, label="Task observations",
            ),
            Line2D(
                [], [], color="#315F78", marker="D", markeredgecolor="white",
                linestyle="none", markersize=8, label="Programmer mean",
            ),
        ],
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        fontsize=17,
        ncol=2,
        handletextpad=0.4,
        columnspacing=1.2,
    )
    _save(fig, "paper_programmer_quality_boxplot")

    FIGURES.mkdir(parents=True, exist_ok=True)
    mapping = pd.DataFrame(
        {
            "Programmer": [labels[participant_id] for participant_id in order],
            "Participant": order,
            "AggregateQuality_Mean": [
                participant_means.loc[participant_id] for participant_id in order
            ],
            "TaskCount": [len(values) for values in observations],
        }
    )
    mapping_path = FIGURES / "paper_programmer_quality_boxplot_mapping.csv"
    mapping.to_csv(mapping_path, index=False)
    print(f"Created {mapping_path}")


def _correlation_figure(correlations):
    fig, axes = plt.subplots(
        1, 3, figsize=(8.5, 4.0), sharex=True, sharey=True, layout="constrained"
    )
    image = None
    panel_titles = ["(a) Fix. Count", "(b) Fix. Dur", "(c) Switches"]
    for index, (ax, (model, _)) in enumerate(zip(axes, MODELS)):
        frame = correlations.loc[correlations["Model"].eq(model)]
        matrix = frame.pivot(index="Category1", columns="Category2", values="Pearson")
        matrix = matrix.reindex(index=CATEGORIES, columns=CATEGORIES)
        if matrix.isna().any().any():
            raise ValueError(f"{model}: correlation matrix has missing cells.")
        edges = np.arange(len(CATEGORIES) + 1) - 0.5
        image = ax.pcolormesh(
            edges,
            edges,
            matrix.to_numpy(),
            vmin=-1,
            vmax=1,
            cmap=CORRELATION_CMAP,
            shading="flat",
        )
        ax.set_aspect("equal")
        ax.set_ylim(len(CATEGORIES) - 0.5, -0.5)
        ax.set_title(panel_titles[index], fontsize=12, fontweight="bold", loc="center", pad=4)
        ax.set_xticks(np.arange(len(CATEGORIES)), CORRELATION_LABELS)
        ax.tick_params(axis="x", labelsize=12, length=0, pad=2, labelrotation=90)
        ax.tick_params(axis="y", labelsize=12, length=0, pad=2)
        ax.set_xticks(np.arange(-0.5, len(CATEGORIES), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(CATEGORIES), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.75)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.spines[:].set_visible(False)
        for label in ax.get_xticklabels():
            label.set_ha("right")
            label.set_rotation_mode("anchor")
    axes[0].set_yticks(np.arange(len(CATEGORIES)), CORRELATION_LABELS)
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    colorbar = fig.colorbar(
        image,
        ax=axes,
        fraction=0.01,
        pad=0.015,
        shrink=0.38,
        aspect=25,
        ticks=[-1, 0, 1],
    )
    colorbar.solids.set_rasterized(False)
    colorbar.set_label("Pearson r", fontsize=12, labelpad=2)
    colorbar.ax.tick_params(labelsize=12, length=2, pad=1)
    _save(fig, "paper_semantic_correlations", tight=True)


def _coefficient_figure(coefficients):
    fig, axes = plt.subplots(
        1, 3, figsize=(7.1, 4.45), sharex=True, sharey=True, layout="constrained"
    )
    shared_limit = float(
        np.ceil(coefficients[["CI_Lower", "CI_Upper"]].abs().to_numpy().max() * 10) / 10 + 0.1
    )
    y = np.arange(len(CATEGORIES))
    for ax, (model, title) in zip(axes, MODELS):
        frame = coefficients.loc[coefficients["Model"].eq(model)].copy()
        frame["Category"] = frame["Predictor"].str.extract(
            r"Semantic(?:FC|FD|Switch)_(.+?)_(?:MeanProportion|WeightedMean|MeanShareOfReportedTokenSwitchEvents)_z$"
        )
        if frame["Category"].isna().any() or set(frame["Category"]) != {
            "FunctionMethodDeclaration",
            "ConditionalStatement",
            "Parameter",
            "VariableDeclaration",
            "Argument",
            "Loop",
            "MethodCall",
            "ConditionalBlock",
        }:
            raise ValueError(f"{model}: could not map all eight category coefficients.")
        lookup = frame.set_index("Category")
        suffix_map = {
            "Function/Method Declaration": "FunctionMethodDeclaration",
            "Conditional Statement": "ConditionalStatement",
            "Parameter": "Parameter",
            "Variable Declaration": "VariableDeclaration",
            "Argument": "Argument",
            "Loop": "Loop",
            "Method Call": "MethodCall",
            "Conditional Block": "ConditionalBlock",
        }
        ordered = lookup.loc[[suffix_map[category] for category in CATEGORIES]]
        estimates = ordered["StandardizedEstimate"].to_numpy()
        lower = ordered["CI_Lower"].to_numpy()
        upper = ordered["CI_Upper"].to_numpy()
        ax.axvline(0, color="#888888", linewidth=0.8, zorder=1)
        model_color = MODEL_COLORS[model]
        ax.errorbar(
            estimates,
            y,
            xerr=np.vstack([estimates - lower, upper - estimates]),
            fmt="o",
            markersize=4,
            color=model_color,
            ecolor=model_color,
            elinewidth=1.1,
            capsize=2.2,
            markeredgecolor="#35434A",
            markeredgewidth=0.5,
            zorder=3,
        )
        ax.set_title(title, fontsize=8, pad=7)
        ax.set_xlim(-shared_limit, shared_limit)
        ax.set_xticks(np.arange(-2, 3, 1))
        ax.set_xlabel("Standardized coefficient (β)", fontsize=7)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.tick_params(axis="y", labelsize=6.5, length=0, pad=2)
        ax.grid(axis="x", color="#dddddd", linewidth=0.55)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_yticks(y, LABELS)
    axes[0].invert_yaxis()
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    _save(fig, "paper_semantic_coefficients")


def main():
    task, quality, correlations, coefficients = _read_sources()
    values, mean, sd = _quality_figure(quality)
    _quality_boxplot(task, quality)
    _correlation_figure(correlations)
    _coefficient_figure(coefficients)
    print(
        f"Quality figure source check: N={len(values)}, range=({values.min():.2f}, "
        f"{values.max():.2f}), mean={mean:.2f}, SD={sd:.2f}."
    )
    print("Paper figures generated from final datasets and fitted-model outputs only.")


if __name__ == "__main__":
    main()
