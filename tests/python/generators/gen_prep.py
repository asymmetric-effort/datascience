"""
Sklearn cross-validation fixture generator for lib/prep/transform.

Generates deterministic test cases using sklearn's preprocessing module
and stores inputs + expected outputs as JSON fixtures for Go cross-validation tests.
"""

import numpy as np
import json


def _a(x):
    """Convert ndarray to nested list for JSON serialization."""
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return float(x)
    return x


def generate():
    try:
        from sklearn.preprocessing import (
            StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler,
            LabelEncoder
        )
    except ImportError:
        print("WARNING: sklearn not installed, skipping prep fixtures")
        return []

    test_cases = []

    # Shared test data
    X = np.array([
        [1.0, 10.0, 100.0],
        [2.0, 20.0, 200.0],
        [3.0, 30.0, 300.0],
        [4.0, 40.0, 400.0],
        [5.0, 50.0, 500.0],
    ])

    # =========================================================================
    # StandardScaler
    # =========================================================================

    ss = StandardScaler()
    X_ss = ss.fit_transform(X)
    X_ss_inv = ss.inverse_transform(X_ss)

    test_cases.append({
        "name": "standard_scaler_fit_transform",
        "category": "standard_scaler",
        "input": {"X": _a(X)},
        "expected": {
            "transformed": _a(X_ss),
            "mean": _a(ss.mean_),
            "std": _a(ss.scale_),
            "inverse": _a(X_ss_inv),
        }
    })

    # StandardScaler without mean
    ss_no_mean = StandardScaler(with_mean=False)
    X_ss_nm = ss_no_mean.fit_transform(X)

    test_cases.append({
        "name": "standard_scaler_no_mean",
        "category": "standard_scaler",
        "input": {"X": _a(X), "with_mean": False},
        "expected": {
            "transformed": _a(X_ss_nm),
        }
    })

    # StandardScaler without std
    ss_no_std = StandardScaler(with_std=False)
    X_ss_ns = ss_no_std.fit_transform(X)

    test_cases.append({
        "name": "standard_scaler_no_std",
        "category": "standard_scaler",
        "input": {"X": _a(X), "with_std": False},
        "expected": {
            "transformed": _a(X_ss_ns),
        }
    })

    # =========================================================================
    # MinMaxScaler
    # =========================================================================

    mms = MinMaxScaler()
    X_mms = mms.fit_transform(X)
    X_mms_inv = mms.inverse_transform(X_mms)

    test_cases.append({
        "name": "minmax_scaler_fit_transform",
        "category": "minmax_scaler",
        "input": {"X": _a(X)},
        "expected": {
            "transformed": _a(X_mms),
            "data_min": _a(mms.data_min_),
            "data_max": _a(mms.data_max_),
            "inverse": _a(X_mms_inv),
        }
    })

    # MinMaxScaler with custom range
    mms_custom = MinMaxScaler(feature_range=(-1, 1))
    X_mms_c = mms_custom.fit_transform(X)

    test_cases.append({
        "name": "minmax_scaler_custom_range",
        "category": "minmax_scaler",
        "input": {"X": _a(X), "feature_range": [-1, 1]},
        "expected": {
            "transformed": _a(X_mms_c),
        }
    })

    # =========================================================================
    # RobustScaler
    # =========================================================================

    rs = RobustScaler()
    X_rs = rs.fit_transform(X)
    X_rs_inv = rs.inverse_transform(X_rs)

    test_cases.append({
        "name": "robust_scaler_fit_transform",
        "category": "robust_scaler",
        "input": {"X": _a(X)},
        "expected": {
            "transformed": _a(X_rs),
            "center": _a(rs.center_),
            "scale": _a(rs.scale_),
            "inverse": _a(X_rs_inv),
        }
    })

    # =========================================================================
    # MaxAbsScaler
    # =========================================================================

    mas = MaxAbsScaler()
    X_with_neg = np.array([
        [-2.0, 10.0],
        [1.0, -5.0],
        [4.0, 20.0],
    ])
    X_mas = mas.fit_transform(X_with_neg)
    X_mas_inv = mas.inverse_transform(X_mas)

    test_cases.append({
        "name": "maxabs_scaler_fit_transform",
        "category": "maxabs_scaler",
        "input": {"X": _a(X_with_neg)},
        "expected": {
            "transformed": _a(X_mas),
            "max_abs": _a(mas.max_abs_),
            "inverse": _a(X_mas_inv),
        }
    })

    # =========================================================================
    # LabelEncoder
    # =========================================================================

    le = LabelEncoder()
    labels = ["cat", "dog", "fish", "cat", "dog"]
    codes = le.fit_transform(labels)
    inverse = le.inverse_transform(codes)

    test_cases.append({
        "name": "label_encoder_fit_transform",
        "category": "label_encoder",
        "input": {"labels": labels},
        "expected": {
            "codes": _a(codes),
            "classes": list(le.classes_),
            "inverse": list(inverse),
        }
    })

    # =========================================================================
    # OneHotEncoder
    # =========================================================================

    from sklearn.preprocessing import OneHotEncoder as SklearnOHE

    ohe_X = np.array([[0], [1], [2], [1], [0]])
    ohe = SklearnOHE(sparse_output=False)
    ohe_Xt = ohe.fit_transform(ohe_X)

    test_cases.append({
        "name": "onehot_encoder_fit_transform",
        "category": "onehot_encoder",
        "input": {"X": _a(ohe_X)},
        "expected": {
            "transformed": _a(ohe_Xt),
            "categories": [_a(c) for c in ohe.categories_],
        }
    })

    # OneHotEncoder drop='first'
    ohe_drop = SklearnOHE(sparse_output=False, drop='first')
    ohe_drop_Xt = ohe_drop.fit_transform(ohe_X)

    test_cases.append({
        "name": "onehot_encoder_drop_first",
        "category": "onehot_encoder",
        "input": {"X": _a(ohe_X), "drop": "first"},
        "expected": {
            "transformed": _a(ohe_drop_Xt),
        }
    })

    # OneHotEncoder multi-column
    ohe_multi_X = np.array([[0, 0], [1, 1], [2, 0], [1, 1]])
    ohe_multi = SklearnOHE(sparse_output=False)
    ohe_multi_Xt = ohe_multi.fit_transform(ohe_multi_X)

    test_cases.append({
        "name": "onehot_encoder_multi_column",
        "category": "onehot_encoder",
        "input": {"X": _a(ohe_multi_X)},
        "expected": {
            "transformed": _a(ohe_multi_Xt),
            "n_output_cols": ohe_multi_Xt.shape[1],
        }
    })

    return test_cases


if __name__ == "__main__":
    cases = generate()
    output = {
        "generator": "gen_prep",
        "test_cases": cases,
    }
    print(json.dumps(output, indent=2))
