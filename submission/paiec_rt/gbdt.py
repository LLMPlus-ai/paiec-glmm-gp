"""Evaluate a LightGBM model from its JSON dump using numpy only.

Trees are flattened into arrays (feature, threshold, default_left, children,
leaf values) so prediction is a vectorised walk over all rows at once. Only
numerical '<=' splits are used by our models; categorical splits are rejected
when the model is exported.
"""

import json

import numpy as np


class FlatForest:
    def __init__(self, path):
        with open(path) as f:
            spec = json.load(f)
        self.n_features = spec["n_features"]
        self.trees = [
            {k: np.asarray(v) for k, v in tree.items()} for tree in spec["trees"]
        ]
        self.init_score = float(spec.get("init_score", 0.0))

    def raw_score(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        n = X.shape[0]
        out = np.full(n, self.init_score)
        rows = np.arange(n)
        for t in self.trees:
            node = np.zeros(n, dtype=np.int64)
            # Internal nodes are >= 0, leaves are encoded as ~leaf_index (< 0).
            active = node >= 0
            while active.any():
                idx = node[active]
                feat = t["feature"][idx]
                val = X[rows[active], feat]
                thr = t["threshold"][idx]
                missing = np.isnan(val)
                go_left = np.where(missing, t["default_left"][idx], val <= thr)
                node[active] = np.where(go_left, t["left"][idx], t["right"][idx])
                active = node >= 0
            out += t["leaf_value"][~node]
        return out


def export_lightgbm(booster, path):
    """Flatten a trained lightgbm.Booster into the JSON format read above."""
    dump = booster.dump_model()
    trees = []
    for info in dump["tree_info"]:
        feature, threshold, default_left, left, right, leaf_value = [], [], [], [], [], []

        def visit(node):
            if "leaf_index" in node or "leaf_value" in node and "split_index" not in node:
                leaf_value.append(float(node["leaf_value"]))
                return ~(len(leaf_value) - 1)
            if node.get("decision_type", "<=") != "<=":
                raise ValueError("only numerical <= splits are supported")
            i = len(feature)
            feature.append(int(node["split_feature"]))
            threshold.append(float(node["threshold"]))
            # missing_type None means NaN is treated as zero by LightGBM.
            mt = node.get("missing_type", "None")
            default_left.append(bool(node["default_left"]) if mt == "NaN" else (0.0 <= float(node["threshold"])))
            left.append(0)
            right.append(0)
            left[i] = visit(node["left_child"])
            right[i] = visit(node["right_child"])
            return i

        root = info["tree_structure"]
        if "split_index" not in root:
            leaf_value.append(float(root["leaf_value"]))
            feature, threshold, default_left, left, right = [0], [np.inf], [True], [~0], [~0]
        else:
            visit(root)
        trees.append({"feature": feature, "threshold": threshold, "default_left": default_left,
                      "left": left, "right": right, "leaf_value": leaf_value})
    with open(path, "w") as f:
        json.dump({"n_features": booster.num_feature(), "trees": trees}, f)
