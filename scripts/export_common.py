from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.polynomial import Chebyshev, Polynomial
from sklearn.metrics import f1_score
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


@dataclass
class DatasetSpec:
    data_id: int
    test_size: int | None
    learning_rate: float
    n_estimators: int
    max_depth: int
    num_class: int


DATASETS = {
    "mnist": DatasetSpec(
        data_id=554,
        test_size=None,
        learning_rate=0.1,
        n_estimators=100,
        max_depth=7,
        num_class=10,
    ),
    "credit": DatasetSpec(
        data_id=42477,
        test_size=2000,
        learning_rate=0.1,
        n_estimators=300,
        max_depth=3,
        num_class=2,
    ),
}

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


def build_export_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-home", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cheb-degree", type=int, default=24)
    parser.add_argument("--steepness", type=float, default=128.0)
    parser.add_argument("--paper-repro", action="store_true")
    parser.add_argument("--degrees", type=str, default="12,16,20,24")
    parser.add_argument("--steepnesses", type=str, default="64,128")
    parser.add_argument("--export-degree", type=int, default=24)
    parser.add_argument("--export-steepness", type=float, default=128.0)
    return parser


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def candidate_data_homes(dataset: str, output_dir: Path, requested: Path | None) -> list[Path]:
    candidates: list[Path] = []
    if requested is not None:
        candidates.append(requested)

    root = repo_root()
    candidates.extend(
        [
            output_dir / "_sklearn_cache",
            root / "artifacts" / dataset / "_sklearn_cache",
            root / "artifacts" / f"{dataset}_full" / "_sklearn_cache",
        ]
    )

    seen: set[Path] = set()
    unique: list[Path] = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(candidate)
    return unique


def resolve_data_home(dataset: str, output_dir: Path, requested: Path | None) -> Path:
    for candidate in candidate_data_homes(dataset, output_dir, requested):
        if candidate.exists():
            return candidate
    return output_dir / "_sklearn_cache"


def fetch_dataset(name: str, spec: DatasetSpec, data_home: Path) -> tuple[np.ndarray, np.ndarray]:
    frame = fetch_openml(data_id=spec.data_id, as_frame=False, parser="auto", data_home=str(data_home))
    x = frame.data.astype(np.float64)
    y = frame.target.astype(np.int64)
    if name == "mnist":
        x /= 255.0
    return x, y


def split_dataset(name: str, spec: DatasetSpec, x: np.ndarray, y: np.ndarray):
    if name == "mnist":
        return x[:60000], x[60000:], y[:60000], y[60000:]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=spec.test_size,
        random_state=2019,
        stratify=y,
    )
    return x_train, x_test, y_train, y_test


def scale_features(x_train: np.ndarray, x_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mins = x_train.min(axis=0)
    maxs = x_train.max(axis=0)
    spans = np.where((maxs - mins) == 0.0, 1.0, maxs - mins)
    return (x_train - mins) / spans, (x_test - mins) / spans


def load_and_prepare_dataset(
    dataset: str, spec: DatasetSpec, output_dir: Path, requested_data_home: Path | None
) -> tuple[Path, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    output_dir.mkdir(parents=True, exist_ok=True)
    data_home = resolve_data_home(dataset, output_dir, requested_data_home)
    data_home.mkdir(parents=True, exist_ok=True)

    x, y = fetch_dataset(dataset, spec, data_home)
    x_train, x_test, y_train, y_test = split_dataset(dataset, spec, x, y)
    x_train, x_test = scale_features(x_train, x_test)
    return data_home, x_train, x_test, y_train, y_test


def predictions_from_raw_scores(raw_scores: np.ndarray) -> np.ndarray:
    if raw_scores.shape[1] == 1:
        return (raw_scores[:, 0] >= 0).astype(int)
    return np.argmax(raw_scores, axis=1)


def resolved_limit(limit: int | None, row_count: int) -> int:
    if limit is None or limit <= 0:
        return row_count
    return min(limit, row_count)


def chebyshev_power_coeffs(degree: int, steepness: float) -> np.ndarray:
    xs = np.linspace(-1.0, 1.0, 4097)
    ys = 1.0 / (1.0 + np.exp(-steepness * xs))
    cheb = Chebyshev.fit(xs, ys, degree, domain=[-1.0, 1.0])
    poly: Polynomial = cheb.convert(kind=Polynomial)
    coeffs = poly.coef
    if coeffs.shape[0] < degree + 1:
        coeffs = np.pad(coeffs, (0, degree + 1 - coeffs.shape[0]))
    return coeffs


def write_matrix(path: Path, matrix: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in matrix:
            handle.write(",".join(f"{float(v):.12g}" for v in row))
            handle.write("\n")


def write_vector(path: Path, values: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(f"{int(value)}\n")


def write_coeffs(path: Path, coeffs: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for coeff in coeffs:
            handle.write(f"{float(coeff):.18g}\n")


def write_export_artifacts(
    output_dir: Path,
    dataset: str,
    model_lines: list[str],
    features: np.ndarray,
    labels: np.ndarray,
    raw_scores: np.ndarray,
    cheb_degree: int,
    steepness: float,
) -> None:
    normalized_lines = model_lines.copy()
    normalized_lines[0] = f"dataset\t{dataset}"
    (output_dir / "model.txt").write_text("\n".join(normalized_lines) + "\n", encoding="utf-8")
    write_matrix(output_dir / "features.csv", features)
    write_vector(output_dir / "labels.txt", labels)
    write_matrix(output_dir / "scores.csv", raw_scores)
    write_coeffs(output_dir / "coeffs.txt", chebyshev_power_coeffs(cheb_degree, steepness))


def write_training_summary(
    output_dir: Path,
    dataset: str,
    spec: DatasetSpec,
    sample_count: int,
    test_count: int,
    exact_micro_f1: float,
    cheb_degree: int,
    steepness: float,
    data_home: Path,
    trainer: str | None = None,
) -> None:
    lines = [f"dataset={dataset}"]
    if trainer is not None:
        lines.append(f"trainer={trainer}")
    lines.extend(
        [
            f"samples={sample_count}",
            f"test_samples={test_count}",
            f"exact_micro_f1={exact_micro_f1:.6f}",
            f"learning_rate={spec.learning_rate}",
            f"n_estimators={spec.n_estimators}",
            f"max_depth={spec.max_depth}",
            f"chebyshev_degree={cheb_degree}",
            f"steepness={steepness}",
            f"data_home={data_home.resolve()}",
        ]
    )
    (output_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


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


def evaluate_tree(bundle_tree: Tree, x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    decisions: dict[int, np.ndarray] = {}
    for node in bundle_tree.nodes.values():
        if node.is_leaf:
            continue
        diff = node.threshold - x[:, node.feature]
        decisions[node.id] = np.polynomial.polynomial.polyval(diff, coeffs)

    cache: dict[int, np.ndarray] = {}

    def walk(node_id: int) -> np.ndarray:
        cached = cache.get(node_id)
        if cached is not None:
            return cached

        node = bundle_tree.nodes[node_id]
        if node.is_leaf:
            value = np.full(x.shape[0], node.leaf_value, dtype=np.float64)
        else:
            gate = decisions[node.id]
            left = walk(node.left)
            right = walk(node.right)
            value = gate * (left - right) + right
        cache[node_id] = value
        return value

    score = walk(bundle_tree.root_id)
    if abs(bundle_tree.weight - 1.0) > 1e-12:
        score = score * bundle_tree.weight
    return score


def evaluate_bundle(bundle: ModelBundle, x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    outputs = np.zeros((x.shape[0], bundle.n_outputs), dtype=np.float64)
    for bundle_tree in bundle.trees:
        outputs[:, bundle_tree.output_index] += evaluate_tree(bundle_tree, x, coeffs)
    return outputs


def mean_abs_gap(lhs: np.ndarray, rhs: np.ndarray) -> float:
    return float(np.mean(np.abs(lhs - rhs)))


def write_repro_report_files(
    output_dir: Path,
    dataset: str,
    sample_count: int,
    test_count: int,
    data_home: Path,
    exact_micro_f1: float,
    paper_exact_micro_f1: float,
    rows: list[dict[str, float | int]],
    trainer: str | None = None,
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

    summary_lines = [f"dataset={dataset}"]
    if trainer is not None:
        summary_lines.append(f"trainer={trainer}")
    summary_lines.extend(
        [
            f"samples={sample_count}",
            f"test_samples={test_count}",
            f"data_home={data_home.resolve()}",
            f"paper_exact_micro_f1={paper_exact_micro_f1:.6f}",
            f"current_exact_micro_f1={exact_micro_f1:.6f}",
            f"exact_micro_f1_gap_vs_paper={exact_micro_f1 - paper_exact_micro_f1:.6f}",
            f"sweep_csv={csv_path.resolve()}",
        ]
    )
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

    report = {
        "dataset": dataset,
        "samples": sample_count,
        "test_samples": test_count,
        "data_home": str(data_home.resolve()),
        "paper_baseline": PAPER_BASELINES[dataset],
        "current_exact_micro_f1": exact_micro_f1,
        "rows": rows,
    }
    if trainer is not None:
        report["trainer"] = trainer
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def run_export_pipeline(
    args: argparse.Namespace,
    train_model_fn: Callable[[DatasetSpec, np.ndarray, np.ndarray], Any],
    raw_scores_fn: Callable[[Any, np.ndarray], np.ndarray],
    export_tree_lines_fn: Callable[[Any, int, int], list[str]],
    trainer: str | None = None,
) -> None:
    spec = DATASETS[args.dataset]
    data_home, x_train, x_test, y_train, y_test = load_and_prepare_dataset(
        args.dataset, spec, args.output_dir, args.data_home
    )

    model = train_model_fn(spec, x_train, y_train)
    limit = resolved_limit(args.limit, x_test.shape[0])
    raw_scores = raw_scores_fn(model, x_test[:limit])

    pred = predictions_from_raw_scores(raw_scores)
    micro = f1_score(y_test[:limit], pred, average="micro")
    lines = export_tree_lines_fn(model, x_train.shape[1], raw_scores.shape[1])

    write_export_artifacts(
        output_dir=args.output_dir,
        dataset=args.dataset,
        model_lines=lines,
        features=x_test[:limit],
        labels=y_test[:limit],
        raw_scores=raw_scores,
        cheb_degree=args.cheb_degree,
        steepness=args.steepness,
    )
    write_training_summary(
        output_dir=args.output_dir,
        dataset=args.dataset,
        spec=spec,
        sample_count=limit,
        test_count=x_test.shape[0],
        exact_micro_f1=micro,
        cheb_degree=args.cheb_degree,
        steepness=args.steepness,
        data_home=data_home,
        trainer=trainer,
    )


def run_repro_pipeline(
    args: argparse.Namespace,
    train_model_fn: Callable[[DatasetSpec, np.ndarray, np.ndarray], Any],
    raw_scores_fn: Callable[[Any, np.ndarray], np.ndarray],
    export_tree_lines_fn: Callable[[Any, int, int], list[str]],
    trainer: str | None = None,
) -> None:
    spec = DATASETS[args.dataset]
    data_home, x_train, x_test, y_train, y_test = load_and_prepare_dataset(
        args.dataset, spec, args.output_dir, args.data_home
    )

    limit = resolved_limit(args.limit, x_test.shape[0])
    x_eval = x_test[:limit]
    y_eval = y_test[:limit]

    model = train_model_fn(spec, x_train, y_train)
    exact_scores = raw_scores_fn(model, x_eval)
    exact_pred = predictions_from_raw_scores(exact_scores)
    exact_micro_f1 = f1_score(y_eval, exact_pred, average="micro")

    lines = export_tree_lines_fn(model, x_train.shape[1], exact_scores.shape[1])
    lines[0] = f"dataset\t{args.dataset}"
    bundle = parse_model_lines(lines)

    rows: list[dict[str, float | int]] = []
    for degree in parse_int_grid(args.degrees):
        for steepness in parse_float_grid(args.steepnesses):
            coeffs = chebyshev_power_coeffs(degree, steepness)
            approx_scores = evaluate_bundle(bundle, x_eval, coeffs)
            approx_pred = predictions_from_raw_scores(approx_scores)
            rows.append(
                {
                    "degree": degree,
                    "steepness": steepness,
                    "exact_micro_f1": exact_micro_f1,
                    "approx_micro_f1": f1_score(y_eval, approx_pred, average="micro"),
                    "paper_exact_micro_f1": PAPER_BASELINES[args.dataset]["exact_micro_f1"],
                    "paper_encrypted_micro_f1": PAPER_BASELINES[args.dataset]["encrypted_micro_f1"],
                    "mean_abs_score_gap": mean_abs_gap(exact_scores, approx_scores),
                    **approx_metrics(coeffs, steepness),
                }
            )

    bundle_dir = args.output_dir / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    write_export_artifacts(
        output_dir=bundle_dir,
        dataset=args.dataset,
        model_lines=lines,
        features=x_eval,
        labels=y_eval,
        raw_scores=exact_scores,
        cheb_degree=args.export_degree,
        steepness=args.export_steepness,
    )
    write_training_summary(
        output_dir=bundle_dir,
        dataset=args.dataset,
        spec=spec,
        sample_count=limit,
        test_count=x_test.shape[0],
        exact_micro_f1=exact_micro_f1,
        cheb_degree=args.export_degree,
        steepness=args.export_steepness,
        data_home=data_home,
        trainer=trainer,
    )
    write_repro_report_files(
        output_dir=args.output_dir,
        dataset=args.dataset,
        sample_count=limit,
        test_count=x_test.shape[0],
        data_home=data_home,
        exact_micro_f1=exact_micro_f1,
        paper_exact_micro_f1=PAPER_BASELINES[args.dataset]["exact_micro_f1"],
        rows=rows,
        trainer=trainer,
    )
