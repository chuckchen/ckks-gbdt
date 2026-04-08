from __future__ import annotations

import argparse
import json

import numpy as np
import xgboost as xgb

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


def train_model(spec: DatasetSpec, x_train: np.ndarray, y_train: np.ndarray) -> xgb.XGBClassifier:
    params: dict[str, int | float | str] = {
        "booster": "gbtree",
        "learning_rate": spec.learning_rate,
        "n_estimators": spec.n_estimators,
        "max_depth": spec.max_depth,
        "objective": "multi:softprob" if spec.num_class > 2 else "binary:logistic",
        "random_state": 2019,
        "n_jobs": 4,
        "verbosity": 0,
        "tree_method": "hist",
    }
    if spec.num_class > 2:
        params["num_class"] = spec.num_class

    model = xgb.XGBClassifier(**params)
    model.fit(x_train, y_train)
    return model


def raw_scores_from_model(model: xgb.XGBClassifier, x_test: np.ndarray) -> np.ndarray:
    raw_scores = model.predict(x_test, output_margin=True)
    if raw_scores.ndim == 1:
        return raw_scores.reshape(-1, 1)
    return raw_scores


def split_feature_index(split_name: str) -> int:
    if split_name.startswith("f") and split_name[1:].isdigit():
        return int(split_name[1:])
    raise ValueError(f"Unsupported XGBoost split name: {split_name}")


def export_tree_lines(model: xgb.XGBClassifier, n_features: int, n_outputs: int) -> list[str]:
    booster = model.get_booster()
    dumped = booster.get_dump(dump_format="json")
    lines = [
        "dataset\tplaceholder",
        f"n_features\t{n_features}",
        f"n_outputs\t{n_outputs}",
    ]

    for tree_index, raw_tree in enumerate(dumped):
        tree = json.loads(raw_tree)
        output_index = tree_index % n_outputs
        node_ids: dict[int, int] = {}
        next_id = 0

        def walk(node: dict[str, object]) -> None:
            nonlocal next_id
            source_id = int(node["nodeid"])
            node_ids[source_id] = next_id
            next_id += 1
            for child in node.get("children", []):
                walk(child)

        walk(tree)
        lines.append(f"tree\t{output_index}\t1.0\t{node_ids[int(tree['nodeid'])]}")

        def emit(node: dict[str, object]) -> None:
            node_id = node_ids[int(node["nodeid"])]
            if "leaf" in node:
                lines.append(f"leaf\t{node_id}\t{float(node['leaf'])}")
                return

            children = {int(child["nodeid"]): child for child in node["children"]}
            left_child = children[int(node["yes"])]
            right_child = children[int(node["no"])]
            lines.append(
                "node\t{node_id}\t{feature}\t{threshold}\t{left}\t{right}".format(
                    node_id=node_id,
                    feature=split_feature_index(str(node["split"])),
                    threshold=float(node["split_condition"]),
                    left=node_ids[int(left_child["nodeid"])],
                    right=node_ids[int(right_child["nodeid"])],
                )
            )
            emit(left_child)
            emit(right_child)

        emit(tree)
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
        trainer="xgboost",
    )


if __name__ == "__main__":
    main()
