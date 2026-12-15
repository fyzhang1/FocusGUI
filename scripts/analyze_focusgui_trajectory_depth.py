#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from lmms_eval.tasks.agentcpm_gui.utils import eval_logger, evaluate_omni_step  # noqa: E402

eval_logger.remove()


METRICS = ("type_match", "exact_match")
DISPLAY_METRICS = {"type_match": "Action Type Match", "exact_match": "Exact Action Match"}
STEP_LABELS = ("0", "1", "2", "3+")
CATEGORY_DEPTH_LABELS = STEP_LABELS
CATEGORY_ORDER = (
    ("overall", "Overall"),
    ("localization", "Localization"),
    ("semantic_understanding", "Semantic"),
    ("cross_modal_discrimination", "Cross-modal"),
    ("temporal_reasoning", "Temporal"),
    ("instant_response", "Instant"),
)


def load_docs() -> List[Dict]:
    docs: List[Dict] = []
    for chunk in (0, 1):
        path = REPO_ROOT / f"data/qwen2_5_omni_chunks/chunk{chunk}.json"
        for doc_id, doc in enumerate(json.loads(path.read_text(encoding="utf-8"))):
            row = dict(doc)
            row.update(chunk=chunk, doc_id=doc_id, global_id=len(docs))
            docs.append(row)
    return docs


def score_predictions(report: Dict, docs: Sequence[Dict]) -> Dict[int, Dict]:
    scope = report["evaluation_scope"]
    if scope["split"] != "test" or not scope["is_full_split"]:
        raise ValueError("Expected a full test split")
    scores = {}
    for row in report["records"]:
        index = int(row["global_id"])
        if index in scores or not 0 <= index < len(docs):
            raise ValueError(f"Duplicate or invalid global_id={index}")
        doc = docs[index]
        if any(row[key] != doc.get(key) for key in ("app", "episode_id", "step_index")):
            raise ValueError(f"Observation mismatch at global_id={index}")
        scores[index] = evaluate_omni_step(doc, row["prediction"], coordinate_type="auto")
    if not scores or len(scores) != report["split"]["test_steps"]:
        raise ValueError("Incomplete test predictions")
    return scores


def episode_key(doc: Dict) -> str:
    return f"{doc.get('app')}::{doc.get('episode_id')}"


def category_depth_bin(step_index: int) -> str:
    return str(step_index) if step_index <= 2 else "3+"


def mean_metric(records: Sequence[Dict], method: str, metric: str) -> float:
    return float(np.mean([float(row[method][metric]) for row in records]))


def paired_gain(records: Sequence[Dict], metric: str) -> float:
    return float(np.mean([float(row["focusgui"][metric]) - float(row["raw"][metric]) for row in records]))


def cluster_bootstrap(
    records: Sequence[Dict],
    statistic: Callable[[Sequence[Dict]], float],
    rng: np.random.Generator,
    iterations: int,
) -> Tuple[float, float]:
    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for row in records:
        grouped[row["episode_key"]].append(row)
    keys = list(grouped)
    values = np.empty(iterations, dtype=np.float64)
    for iteration in range(iterations):
        sampled = rng.choice(len(keys), size=len(keys), replace=True)
        boot = [row for key_index in sampled for row in grouped[keys[int(key_index)]]]
        values[iteration] = statistic(boot)
    return tuple(float(x) for x in np.quantile(values, [0.05, 0.95]))


def linear_gain_slope(records: Sequence[Dict], metric: str) -> float:
    x = np.asarray([row["step_index"] for row in records], dtype=np.float64)
    y = np.asarray(
        [float(row["focusgui"][metric]) - float(row["raw"][metric]) for row in records],
        dtype=np.float64,
    )
    return float(np.polyfit(x, y, 1)[0])


def bootstrap_gain_slope(
    records: Sequence[Dict], metric: str, rng: np.random.Generator, iterations: int
) -> Dict:
    supported = [row for row in records if row["step_index"] <= 4]
    estimate = linear_gain_slope(supported, metric)
    low, high = cluster_bootstrap(
        supported, lambda rows: linear_gain_slope(rows, metric), rng, iterations
    )
    return {
        "step_range": "0-4",
        "steps": len(supported),
        "episodes": len({row["episode_key"] for row in supported}),
        "gain_slope_per_step": estimate,
        "gain_slope_percentage_points_per_step": estimate * 100.0,
        "cluster_bootstrap_ci90": [low, high],
        "cluster_bootstrap_ci90_percentage_points": [low * 100.0, high * 100.0],
    }


def matched_depth_contrast(
    records: Sequence[Dict], metric: str, later_step: int, rng: np.random.Generator, iterations: int
) -> Dict:
    grouped: Dict[str, Dict[int, Dict]] = defaultdict(dict)
    for row in records:
        grouped[row["episode_key"]][row["step_index"]] = row
    contrasts = []
    method_values = {"raw": {"initial": [], "later": []}, "focusgui": {"initial": [], "later": []}}
    for steps in grouped.values():
        if 0 not in steps or later_step not in steps:
            continue
        for method in ("raw", "focusgui"):
            method_values[method]["initial"].append(float(steps[0][method][metric]))
            method_values[method]["later"].append(float(steps[later_step][method][metric]))
        initial = method_values["focusgui"]["initial"][-1] - method_values["raw"]["initial"][-1]
        later = method_values["focusgui"]["later"][-1] - method_values["raw"]["later"][-1]
        contrasts.append(later - initial)
    values = np.asarray(contrasts, dtype=np.float64)
    boot = np.empty(iterations, dtype=np.float64)
    for iteration in range(iterations):
        boot[iteration] = float(rng.choice(values, size=len(values), replace=True).mean())
    return {
        "later_step": later_step,
        "matched_episodes": int(len(values)),
        "difference_in_gain": float(values.mean()),
        "difference_in_gain_percentage_points": float(values.mean() * 100.0),
        "cluster_bootstrap_ci90": [float(x) for x in np.quantile(boot, [0.05, 0.95])],
        "cluster_bootstrap_ci90_percentage_points": [
            float(x * 100.0) for x in np.quantile(boot, [0.05, 0.95])
        ],
        "matched_method_accuracy": {
            method: {
                "step0": float(np.mean(method_rows["initial"])),
                f"step{later_step}": float(np.mean(method_rows["later"])),
                "later_minus_step0": float(
                    np.mean(method_rows["later"]) - np.mean(method_rows["initial"])
                ),
            }
            for method, method_rows in method_values.items()
        },
    }


def aggregate_by_step(
    records: Sequence[Dict], rng: np.random.Generator, iterations: int
) -> List[Dict]:
    groups = {label: [] for label in STEP_LABELS}
    for row in records:
        groups[category_depth_bin(row["step_index"])].append(row)
    output = []
    for label in STEP_LABELS:
        rows = groups[label]
        summary = {
            "step": label,
            "steps": len(rows),
            "episodes": len({row["episode_key"] for row in rows}),
            "metrics": {},
        }
        for metric in METRICS:
            metric_summary = {}
            for method in ("raw", "focusgui"):
                estimate = mean_metric(rows, method, metric)
                low, high = cluster_bootstrap(
                    rows,
                    lambda sample, method=method, metric=metric: mean_metric(sample, method, metric),
                    rng,
                    iterations,
                )
                metric_summary[method] = {"mean": estimate, "ci90": [low, high]}
            estimate = paired_gain(rows, metric)
            low, high = cluster_bootstrap(
                rows, lambda sample, metric=metric: paired_gain(sample, metric), rng, iterations
            )
            metric_summary["focusgui_minus_raw"] = {"mean": estimate, "ci90": [low, high]}
            summary["metrics"][metric] = metric_summary
        output.append(summary)
    return output


def aggregate_category_depth(
    records: Sequence[Dict], rng: np.random.Generator, iterations: int
) -> Dict[str, List[Dict]]:
    output: Dict[str, List[Dict]] = {}
    for category, _ in CATEGORY_ORDER:
        category_rows = (
            list(records)
            if category == "overall"
            else [row for row in records if row["task_category_full"] == category]
        )
        bins = {label: [] for label in CATEGORY_DEPTH_LABELS}
        for row in category_rows:
            bins[category_depth_bin(row["step_index"])].append(row)
        output[category] = []
        for label in CATEGORY_DEPTH_LABELS:
            rows = bins[label]
            summary = {
                "depth": label,
                "steps": len(rows),
                "episodes": len({row["episode_key"] for row in rows}),
                "metrics": {},
            }
            for metric in METRICS:
                summary["metrics"][metric] = {}
                for method in ("raw", "focusgui"):
                    estimate = mean_metric(rows, method, metric)
                    low, high = cluster_bootstrap(
                        rows,
                        lambda sample, method=method, metric=metric: mean_metric(
                            sample, method, metric
                        ),
                        rng,
                        iterations,
                    )
                    summary["metrics"][metric][method] = {
                        "mean": estimate,
                        "ci90": [low, high],
                    }
                estimate = paired_gain(rows, metric)
                low, high = cluster_bootstrap(
                    rows,
                    lambda sample, metric=metric: paired_gain(sample, metric),
                    rng,
                    iterations,
                )
                summary["metrics"][metric]["focusgui_minus_raw"] = {
                    "mean": estimate,
                    "ci90": [low, high],
                }
            output[category].append(summary)
    return output


def plot_results(step_results: Sequence[Dict], out_dir: Path) -> None:
    x = np.arange(len(step_results))
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), sharey=True)
    colors = {"raw": "#6B7280", "focusgui": "#007C91"}
    labels = {"raw": "Frozen Qwen", "focusgui": "Qwen + FocusGUI"}
    for axis, metric in zip(axes, METRICS):
        for method in ("raw", "focusgui"):
            means = np.asarray([row["metrics"][metric][method]["mean"] for row in step_results])
            cis = np.asarray([row["metrics"][metric][method]["ci90"] for row in step_results])
            errors = np.vstack([means - cis[:, 0], cis[:, 1] - means])
            axis.errorbar(
                x,
                means * 100.0,
                yerr=np.maximum(errors, 0) * 100.0,
                color=colors[method],
                marker="o",
                markersize=6,
                linewidth=2.2,
                capsize=3,
                label=labels[method],
            )
        axis.set_title(DISPLAY_METRICS[metric], fontsize=12, fontweight="bold")
        axis.set_xticks(x, [row["step"] for row in step_results])
        axis.set_xlabel("Interaction step index")
        axis.grid(axis="y", color="#D1D5DB", linewidth=0.7, alpha=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_ylim(0, 100)
        for position, row in enumerate(step_results):
            axis.text(
                position,
                2.2,
                f"n={row['steps']}",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#4B5563",
            )
    axes[0].set_ylabel("Per-step accuracy (%)")
    axes[1].legend(loc="upper right", frameon=False)
    fig.suptitle("Performance as Interaction Depth Increases", fontsize=14, fontweight="bold")
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"focusgui_performance_vs_step.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_category_depth(category_results: Dict[str, List[Dict]], metric: str, out_dir: Path) -> None:
    colors = {"raw": "#6B7280", "focusgui": "#007C91"}
    labels = {"raw": "Frozen Qwen", "focusgui": "Qwen + FocusGUI"}
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.0), sharex=True, sharey=True)
    for axis, (category, display_category) in zip(axes.flat, CATEGORY_ORDER):
        rows = category_results[category]
        x = np.arange(len(rows))
        for method in ("raw", "focusgui"):
            means = np.asarray([row["metrics"][metric][method]["mean"] for row in rows])
            cis = np.asarray([row["metrics"][metric][method]["ci90"] for row in rows])
            errors = np.vstack([means - cis[:, 0], cis[:, 1] - means])
            axis.errorbar(
                x,
                means * 100.0,
                yerr=np.maximum(errors, 0) * 100.0,
                color=colors[method],
                marker="o",
                markersize=5.5,
                linewidth=2.0,
                capsize=2.5,
                label=labels[method],
            )
        axis.set_title(display_category, fontsize=11.5, fontweight="bold")
        axis.set_xticks(x, CATEGORY_DEPTH_LABELS)
        axis.grid(axis="y", color="#D1D5DB", linewidth=0.7, alpha=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_ylim(0, 100)
        for position, row in enumerate(rows):
            axis.text(
                position,
                2.0,
                f"n={row['steps']}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#4B5563",
            )
    axes[0, 0].set_ylabel("Per-step accuracy (%)")
    axes[1, 0].set_ylabel("Per-step accuracy (%)")
    for axis in axes[1, :]:
        axis.set_xlabel("Interaction step index")
    axes[0, 2].legend(loc="upper right", frameon=False, fontsize=9)
    fig.suptitle(
        f"{DISPLAY_METRICS[metric]} by Task Category and Interaction Depth",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    stem = "focusgui_category_depth_type" if metric == "type_match" else "focusgui_category_depth_exact"
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def markdown_report(report: Dict) -> str:
    lines = [
        "# FocusGUI Trajectory-Depth Analysis",
        "",
        "Both models use recorded action histories.",
        "",
        "## Per-Step Results",
        "",
        "| Step | Steps | Raw Type | FocusGUI Type | Gain | Raw Exact | FocusGUI Exact | Gain |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["by_step"]:
        type_stats = row["metrics"]["type_match"]
        exact_stats = row["metrics"]["exact_match"]
        lines.append(
            f"| {row['step']} | {row['steps']} | {type_stats['raw']['mean']:.4f} | "
            f"{type_stats['focusgui']['mean']:.4f} | {type_stats['focusgui_minus_raw']['mean']:+.4f} | "
            f"{exact_stats['raw']['mean']:.4f} | {exact_stats['focusgui']['mean']:.4f} | "
            f"{exact_stats['focusgui_minus_raw']['mean']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Task-Category Grouped Curves",
            "",
            "| Category | Metric | Step-0 gain | Step-1 gain | Step-2 gain | Step-3+ gain |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for category, display_category in CATEGORY_ORDER:
        rows = report["by_category_and_depth"][category]
        for metric in METRICS:
            gains = [row["metrics"][metric]["focusgui_minus_raw"]["mean"] for row in rows]
            lines.append(
                f"| {display_category} | {DISPLAY_METRICS[metric]} | "
                + " | ".join(f"{gain:+.4f}" for gain in gains)
                + " |"
            )
    lines.extend(
        [
            "",
            "Intervals use 90% episode-clustered bootstrap estimates.",
            "",
            "## Depth-Dependent Gain",
            "",
            "| Metric | Gain slope per step | 90% episode-clustered CI |",
            "|---|---:|---:|",
        ]
    )
    for metric in METRICS:
        result = report["gain_slope_0_to_4"][metric]
        low, high = result["cluster_bootstrap_ci90_percentage_points"]
        lines.append(
            f"| {DISPLAY_METRICS[metric]} | "
            f"{result['gain_slope_percentage_points_per_step']:+.2f} pp | "
            f"[{low:+.2f}, {high:+.2f}] pp |"
        )
    lines.extend(
        [
            "",
            "| Metric | Matched episodes | Step-4 minus step-0 gain | 90% CI |",
            "|---|---:|---:|---:|",
        ]
    )
    for metric in METRICS:
        result = report["matched_step4_vs_step0"][metric]
        low, high = result["cluster_bootstrap_ci90_percentage_points"]
        lines.append(
            f"| {DISPLAY_METRICS[metric]} | {result['matched_episodes']} | "
            f"{result['difference_in_gain_percentage_points']:+.2f} pp | "
            f"[{low:+.2f}, {high:+.2f}] pp |"
        )
    lines.extend(
        [
            "",
            "The matched raw/FocusGUI accuracies underlying that contrast are:",
            "",
            "| Metric | Method | Step 0 | Step 4 | Change |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for metric in METRICS:
        result = report["matched_step4_vs_step0"][metric]
        for method, display_method in (("raw", "Frozen Qwen"), ("focusgui", "Qwen + FocusGUI")):
            values = result["matched_method_accuracy"][method]
            lines.append(
                f"| {DISPLAY_METRICS[metric]} | {display_method} | "
                f"{values['step0']:.4f} | {values['step4']:.4f} | "
                f"{values['later_minus_step0']:+.4f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-results", default="logs/focusgui_qwen/raw_results.json")
    parser.add_argument(
        "--focusgui-results",
        default="logs/focusgui_qwen/results.json",
    )
    parser.add_argument(
        "--out-dir",
        default="reports/focusgui/qwen_ablations/trajectory_depth",
    )
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260826)
    args = parser.parse_args()

    docs = load_docs()
    raw_report = json.loads((REPO_ROOT / args.raw_results).read_text(encoding="utf-8"))
    raw = score_predictions(raw_report, docs)
    focusgui_report = json.loads((REPO_ROOT / args.focusgui_results).read_text(encoding="utf-8"))
    if focusgui_report.get("legacy_classification_head_used") is not False:
        raise ValueError("Expected corrected FocusGUI generation results, not a legacy classification head")
    if not all(focusgui_report.get(key) is True for key in ("backbone_frozen", "decoder_frozen", "lm_head_frozen")):
        raise ValueError("FocusGUI result does not declare a fully frozen backbone, decoder, and LM head")

    focusgui_records = score_predictions(focusgui_report, docs)
    if raw.keys() != focusgui_records.keys():
        raise ValueError("Test IDs differ across runs")
    records = []
    for global_id, focusgui_row in sorted(focusgui_records.items()):
        doc = docs[global_id]
        records.append(
            {
                "global_id": global_id,
                "episode_key": episode_key(doc),
                "step_index": int(doc.get("step_index", doc.get("step_id", 0))),
                "task_category_full": str(doc.get("task_category_full", "unknown")),
                "raw": raw[global_id],
                "focusgui": focusgui_row,
            }
        )

    observed_raw = {metric: mean_metric(records, "raw", metric) for metric in METRICS}
    observed_focusgui = {metric: mean_metric(records, "focusgui", metric) for metric in METRICS}
    rng = np.random.default_rng(args.seed)
    category_depth_results = aggregate_category_depth(records, rng, args.bootstrap_iterations)
    report = {
        "protocol": {
            "analysis_type": "paired",
            "history_mode": "recorded",
            "test_steps": len(records),
            "test_episodes": len({row["episode_key"] for row in records}),
            "raw_source_files": [args.raw_results],
            "focusgui_source": args.focusgui_results,
            "bootstrap_iterations": args.bootstrap_iterations,
            "seed": args.seed,
        },
        "integrity_check": {"raw": observed_raw, "focusgui": observed_focusgui},
        "by_step": aggregate_by_step(records, rng, args.bootstrap_iterations),
        "by_category_and_depth": category_depth_results,
        "gain_slope_0_to_4": {
            metric: bootstrap_gain_slope(records, metric, rng, args.bootstrap_iterations)
            for metric in METRICS
        },
        "matched_step4_vs_step0": {
            metric: matched_depth_contrast(records, metric, 4, rng, args.bootstrap_iterations)
            for metric in METRICS
        },
    }

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "trajectory_depth_statistics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "README.md").write_text(markdown_report(report), encoding="utf-8")
    plot_results(report["by_step"], out_dir)
    for metric in METRICS:
        plot_category_depth(category_depth_results, metric, out_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Wrote trajectory-depth artifacts to {out_dir}")


if __name__ == "__main__":
    main()
