from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial
from sklearn.datasets import fetch_openml
from sklearn.metrics import f1_score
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-home", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cheb-degree", type=int, default=24)
    parser.add_argument("--steepness", type=float, default=128.0)
    return parser.parse_args()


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
    y = frame.target
    if name == "mnist":
        y = y.astype(np.int64)
        x /= 255.0
    else:
        y = y.astype(np.int64)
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


def train_model(spec: DatasetSpec, x_train: np.ndarray, y_train: np.ndarray) -> lgb.LGBMClassifier:
    params: dict[str, Any] = {
        "boosting_type": "gbdt",
        "learning_rate": spec.learning_rate,
        "n_estimators": spec.n_estimators,
        "max_depth": spec.max_depth,
        "num_leaves": 2 ** spec.max_depth,
        "objective": "multiclass" if spec.num_class > 2 else "binary",
        "random_state": 2019,
        "n_jobs": 4,
        "verbosity": -1,
    }
    if spec.num_class > 2:
        params["num_class"] = spec.num_class

    model = lgb.LGBMClassifier(**params)
    model.fit(x_train, y_train)
    return model


def raw_scores_from_model(model: lgb.LGBMClassifier, x_test: np.ndarray) -> np.ndarray:
    raw_scores = model.predict(x_test, raw_score=True)
    if raw_scores.ndim == 1:
        return raw_scores.reshape(-1, 1)
    return raw_scores


def predictions_from_raw_scores(raw_scores: np.ndarray) -> np.ndarray:
    if raw_scores.shape[1] == 1:
        return (raw_scores[:, 0] >= 0).astype(int)
    return np.argmax(raw_scores, axis=1)


def resolved_limit(limit: int | None, row_count: int) -> int:
    if limit is None or limit <= 0:
        return row_count
    return min(limit, row_count)


def export_tree_lines(model: lgb.LGBMClassifier, n_features: int, n_outputs: int) -> list[str]:
    booster = model.booster_
    assert booster is not None
    dumped = booster.dump_model()
    lines = [
        f"dataset\tplaceholder",
        f"n_features\t{n_features}",
        f"n_outputs\t{n_outputs}",
    ]

    for tree in dumped["tree_info"]:
        output_index = tree["tree_index"] % n_outputs
        shrinkage = float(tree["shrinkage"])
        node_ids: dict[int, int] = {}
        next_id = 0

        def walk(node: dict[str, Any]) -> None:
            nonlocal next_id
            node_ids[id(node)] = next_id
            next_id += 1
            if "left_child" in node:
                walk(node["left_child"])
                walk(node["right_child"])

        walk(tree["tree_structure"])
        lines.append(f"tree\t{output_index}\t1.0\t{node_ids[id(tree['tree_structure'])]}")

        def emit(node: dict[str, Any]) -> None:
            node_id = node_ids[id(node)]
            if "left_child" not in node:
                lines.append(f"leaf\t{node_id}\t{float(node['leaf_value']) * shrinkage}")
                return
            left_id = node_ids[id(node["left_child"])]
            right_id = node_ids[id(node["right_child"])]
            lines.append(
                f"node\t{node_id}\t{int(node['split_feature'])}\t{float(node['threshold'])}\t{left_id}\t{right_id}"
            )
            emit(node["left_child"])
            emit(node["right_child"])

        emit(tree["tree_structure"])
        lines.append("endtree")

    return lines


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


def main() -> None:
    args = parse_args()
    spec = DATASETS[args.dataset]
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    data_home = resolve_data_home(args.dataset, out_dir, args.data_home)
    data_home.mkdir(parents=True, exist_ok=True)

    x, y = fetch_dataset(args.dataset, spec, data_home)
    x_train, x_test, y_train, y_test = split_dataset(args.dataset, spec, x, y)
    x_train, x_test = scale_features(x_train, x_test)

    model = train_model(spec, x_train, y_train)
    limit = resolved_limit(args.limit, x_test.shape[0])
    raw_scores = raw_scores_from_model(model, x_test[:limit])

    pred = predictions_from_raw_scores(raw_scores)
    micro = f1_score(y_test[:limit], pred, average="micro")

    lines = export_tree_lines(model, x_train.shape[1], raw_scores.shape[1])
    lines[0] = f"dataset\t{args.dataset}"
    (out_dir / "model.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_matrix(out_dir / "features.csv", x_test[:limit])
    write_vector(out_dir / "labels.txt", y_test[:limit])
    write_matrix(out_dir / "scores.csv", raw_scores)
    write_coeffs(out_dir / "coeffs.txt", chebyshev_power_coeffs(args.cheb_degree, args.steepness))
    (out_dir / "summary.txt").write_text(
        "\n".join(
            [
                f"dataset={args.dataset}",
                f"samples={limit}",
                f"test_samples={x_test.shape[0]}",
                f"exact_micro_f1={micro:.6f}",
                f"learning_rate={spec.learning_rate}",
                f"n_estimators={spec.n_estimators}",
                f"max_depth={spec.max_depth}",
                f"chebyshev_degree={args.cheb_degree}",
                f"steepness={args.steepness}",
                f"data_home={data_home.resolve()}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
