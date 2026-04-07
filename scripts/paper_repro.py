from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from train_and_export import (
    DATASETS,
    chebyshev_power_coeffs,
    export_tree_lines,
    fetch_dataset,
    predictions_from_raw_scores,
    raw_scores_from_model,
    resolve_data_home,
    resolved_limit,
    scale_features,
    split_dataset,
    train_model,
    write_coeffs,
    write_matrix,
    write_vector,
)


PAPER_BASELINES = {
    "mnist": {"exact_micro_f1": 0.912, "encrypted_micro_f1": 0.882, "trees": 100, "max_depth": 7},
    "credit": {"exact_micro_f1": 0.613, "encrypted_micro_f1": 0.601, "trees": 300, "max_depth": 3},
}


@dataclass
class Node:
    id: int
    is_leaf: bool
    feature: int = -1
    threshold: float = 0.0
    left: int = -1
    right: int = -1
    leaf_value: float = 0.0


@dataclass
class Tree:
    output_index: int
    weight: float
    root_id: int
    nodes: dict[int, Node]


@dataclass
class ModelBundle:
    dataset: str
    n_features: int
    n_outputs: int
    trees: list[Tree]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-home", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--degrees", type=str, default="12,16,20,24")
    parser.add_argument("--steepnesses", type=str, default="64,128")
    parser.add_argument("--export-degree", type=int, default=24)
    parser.add_argument("--export-steepness", type=float, default=128.0)
    return parser.parse_args()


def parse_int_grid(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def parse_float_grid(raw: str) -> list[float]:
    return [float(part.strip()) for part in raw.split(",") if part.strip()]


def parse_model_lines(lines: list[str]) -> ModelBundle:
    dataset = "unknown"
    n_features = 0
    n_outputs = 0
    trees: list[Tree] = []
    current_tree: Tree | None = None

    for line in lines:
        if not line:
            continue
        parts = line.split("\t")
        tag = parts[0]
        if tag == "dataset":
            dataset = parts[1]
        elif tag == "n_features":
            n_features = int(parts[1])
        elif tag == "n_outputs":
            n_outputs = int(parts[1])
        elif tag == "tree":
            current_tree = Tree(
                output_index=int(parts[1]),
                weight=float(parts[2]),
                root_id=int(parts[3]),
                nodes={},
            )
        elif tag == "node":
            if current_tree is None:
                raise ValueError("Encountered node outside tree block")
            node = Node(
                id=int(parts[1]),
                is_leaf=False,
                feature=int(parts[2]),
                threshold=float(parts[3]),
                left=int(parts[4]),
                right=int(parts[5]),
            )
            current_tree.nodes[node.id] = node
        elif tag == "leaf":
            if current_tree is None:
                raise ValueError("Encountered leaf outside tree block")
            node = Node(
                id=int(parts[1]),
                is_leaf=True,
                leaf_value=float(parts[2]),
            )
            current_tree.nodes[node.id] = node
        elif tag == "endtree":
            if current_tree is not None:
                trees.append(current_tree)
                current_tree = None

    return ModelBundle(dataset=dataset, n_features=n_features, n_outputs=n_outputs, trees=trees)


def approx_metrics(coeffs: np.ndarray, steepness: float) -> dict[str, float]:
    xs = np.linspace(-1.0, 1.0, 200001)
    sigmoid = 1.0 / (1.0 + np.exp(-steepness * xs))
    step = (xs <= 0.0).astype(np.float64)
    poly = np.polynomial.polynomial.polyval(xs, coeffs)
    return {
        "max_err_vs_sigmoid": float(np.max(np.abs(poly - sigmoid))),
        "mean_err_vs_sigmoid": float(np.mean(np.abs(poly - sigmoid))),
        "max_err_vs_step": float(np.max(np.abs(poly - step))),
        "poly_min": float(np.min(poly)),
        "poly_max": float(np.max(poly)),
    }


def evaluate_tree(tree: Tree, x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    decisions: dict[int, np.ndarray] = {}
    for node in tree.nodes.values():
        if node.is_leaf:
            continue
        diff = node.threshold - x[:, node.feature]
        decisions[node.id] = np.polynomial.polynomial.polyval(diff, coeffs)

    cache: dict[int, np.ndarray] = {}

    def walk(node_id: int) -> np.ndarray:
        cached = cache.get(node_id)
        if cached is not None:
            return cached

        node = tree.nodes[node_id]
        if node.is_leaf:
            value = np.full(x.shape[0], node.leaf_value, dtype=np.float64)
        else:
            gate = decisions[node.id]
            left = walk(node.left)
            right = walk(node.right)
            value = gate * (left - right) + right
        cache[node_id] = value
        return value

    score = walk(tree.root_id)
    if abs(tree.weight - 1.0) > 1e-12:
        score = score * tree.weight
    return score


def evaluate_bundle(bundle: ModelBundle, x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    outputs = np.zeros((x.shape[0], bundle.n_outputs), dtype=np.float64)
    for tree in bundle.trees:
        outputs[:, tree.output_index] += evaluate_tree(tree, x, coeffs)
    return outputs


def mean_abs_gap(lhs: np.ndarray, rhs: np.ndarray) -> float:
    return float(np.mean(np.abs(lhs - rhs)))


def write_report_files(
    output_dir: Path,
    dataset: str,
    sample_count: int,
    test_count: int,
    data_home: Path,
    exact_micro_f1: float,
    paper_exact_micro_f1: float,
    rows: list[dict[str, float | int]],
) -> None:
    csv_path = output_dir / "sweep.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "degree",
            "steepness",
            "exact_micro_f1",
            "approx_micro_f1",
            "paper_exact_micro_f1",
            "paper_encrypted_micro_f1",
            "mean_abs_score_gap",
            "max_err_vs_sigmoid",
            "mean_err_vs_sigmoid",
            "max_err_vs_step",
            "poly_min",
            "poly_max",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    summary_lines = [
        f"dataset={dataset}",
        f"samples={sample_count}",
        f"test_samples={test_count}",
        f"data_home={data_home.resolve()}",
        f"paper_exact_micro_f1={paper_exact_micro_f1:.6f}",
        f"current_exact_micro_f1={exact_micro_f1:.6f}",
        f"exact_micro_f1_gap_vs_paper={exact_micro_f1 - paper_exact_micro_f1:.6f}",
        f"sweep_csv={csv_path.resolve()}",
    ]
    best = max(rows, key=lambda row: float(row["approx_micro_f1"]))
    summary_lines.extend(
        [
            f"best_degree={best['degree']}",
            f"best_steepness={best['steepness']}",
            f"best_approx_micro_f1={float(best['approx_micro_f1']):.6f}",
            f"best_mean_abs_score_gap={float(best['mean_abs_score_gap']):.6f}",
        ]
    )
    (output_dir / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    (output_dir / "report.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "samples": sample_count,
                "test_samples": test_count,
                "data_home": str(data_home.resolve()),
                "paper_baseline": PAPER_BASELINES[dataset],
                "current_exact_micro_f1": exact_micro_f1,
                "rows": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    spec = DATASETS[args.dataset]
    data_home = resolve_data_home(args.dataset, output_dir, args.data_home)
    data_home.mkdir(parents=True, exist_ok=True)

    x, y = fetch_dataset(args.dataset, spec, data_home)
    x_train, x_test, y_train, y_test = split_dataset(args.dataset, spec, x, y)
    x_train, x_test = scale_features(x_train, x_test)

    limit = resolved_limit(args.limit, x_test.shape[0])
    x_eval = x_test[:limit]
    y_eval = y_test[:limit]

    model = train_model(spec, x_train, y_train)
    exact_scores = raw_scores_from_model(model, x_eval)
    exact_pred = predictions_from_raw_scores(exact_scores)
    exact_micro_f1 = f1_score(y_eval, exact_pred, average="micro")

    lines = export_tree_lines(model, x_train.shape[1], exact_scores.shape[1])
    lines[0] = f"dataset\t{args.dataset}"
    bundle = parse_model_lines(lines)

    rows: list[dict[str, float | int]] = []
    for degree in parse_int_grid(args.degrees):
        for steepness in parse_float_grid(args.steepnesses):
            coeffs = chebyshev_power_coeffs(degree, steepness)
            approx_scores = evaluate_bundle(bundle, x_eval, coeffs)
            approx_pred = predictions_from_raw_scores(approx_scores)
            metrics = approx_metrics(coeffs, steepness)
            rows.append(
                {
                    "degree": degree,
                    "steepness": steepness,
                    "exact_micro_f1": exact_micro_f1,
                    "approx_micro_f1": f1_score(y_eval, approx_pred, average="micro"),
                    "paper_exact_micro_f1": PAPER_BASELINES[args.dataset]["exact_micro_f1"],
                    "paper_encrypted_micro_f1": PAPER_BASELINES[args.dataset]["encrypted_micro_f1"],
                    "mean_abs_score_gap": mean_abs_gap(exact_scores, approx_scores),
                    **metrics,
                }
            )

    export_coeffs = chebyshev_power_coeffs(args.export_degree, args.export_steepness)
    (output_dir / "bundle").mkdir(exist_ok=True)
    bundle_dir = output_dir / "bundle"
    (bundle_dir / "model.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_matrix(bundle_dir / "features.csv", x_eval)
    write_vector(bundle_dir / "labels.txt", y_eval)
    write_matrix(bundle_dir / "scores.csv", exact_scores)
    write_coeffs(bundle_dir / "coeffs.txt", export_coeffs)

    write_report_files(
        output_dir=output_dir,
        dataset=args.dataset,
        sample_count=limit,
        test_count=x_test.shape[0],
        data_home=data_home,
        exact_micro_f1=exact_micro_f1,
        paper_exact_micro_f1=PAPER_BASELINES[args.dataset]["exact_micro_f1"],
        rows=rows,
    )

    bundle_summary = [
        f"dataset={args.dataset}",
        f"samples={limit}",
        f"test_samples={x_test.shape[0]}",
        f"exact_micro_f1={exact_micro_f1:.6f}",
        f"learning_rate={spec.learning_rate}",
        f"n_estimators={spec.n_estimators}",
        f"max_depth={spec.max_depth}",
        f"chebyshev_degree={args.export_degree}",
        f"steepness={args.export_steepness}",
        f"data_home={data_home.resolve()}",
    ]
    (bundle_dir / "summary.txt").write_text("\n".join(bundle_summary) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
