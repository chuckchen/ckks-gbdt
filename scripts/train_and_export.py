from __future__ import annotations

import argparse
from typing import Any

import lightgbm as lgb
import numpy as np

try:
    from .export_common import (
        DatasetSpec,
        build_export_parser,
        run_export_pipeline,
        run_repro_pipeline,
    )
except ImportError:
    from export_common import (
        DatasetSpec,
        build_export_parser,
        run_export_pipeline,
        run_repro_pipeline,
    )


def parse_args() -> argparse.Namespace:
    return build_export_parser().parse_args()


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


def main() -> None:
    args = parse_args()
    pipeline = run_repro_pipeline if args.paper_repro else run_export_pipeline
    pipeline(
        args=args,
        train_model_fn=train_model,
        raw_scores_fn=raw_scores_from_model,
        export_tree_lines_fn=export_tree_lines,
        trainer="lightgbm",
    )


if __name__ == "__main__":
    main()
