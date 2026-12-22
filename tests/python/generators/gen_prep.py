"""
Sklearn cross-validation fixture generator for lib/prep/transform.

Generates deterministic test cases using sklearn's preprocessing module
and stores inputs + expected outputs as JSON fixtures for Go cross-validation tests.
"""

import numpy as np
import json


def _a(x):
    """Convert ndarray to nested list for JSON serialization.
    NaN values are replaced with None (JSON null)."""
    if isinstance(x, np.ndarray):
        result = x.tolist()
        return _replace_nan(result)
    if isinstance(x, (np.floating, np.integer)):
        v = float(x)
        return None if np.isnan(v) else v
    if isinstance(x, float) and np.isnan(x):
        return None
    return x


def _replace_nan(obj):
    """Recursively replace NaN with None in nested lists."""
    if isinstance(obj, list):
        return [_replace_nan(item) for item in obj]
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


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

    # =========================================================================
    # SimpleImputer
    # =========================================================================

    from sklearn.impute import SimpleImputer as SklearnImputer

    imp_X = np.array([
        [1.0, 10.0],
        [np.nan, 20.0],
        [3.0, np.nan],
        [4.0, 40.0],
    ])

    # Mean strategy
    imp_mean = SklearnImputer(strategy='mean')
    imp_mean_Xt = imp_mean.fit_transform(imp_X)

    test_cases.append({
        "name": "simple_imputer_mean",
        "category": "simple_imputer",
        "input": {"X": _a(imp_X)},
        "expected": {
            "transformed": _a(imp_mean_Xt),
            "statistics": _a(imp_mean.statistics_),
        }
    })

    # Median strategy
    imp_median = SklearnImputer(strategy='median')
    imp_median_Xt = imp_median.fit_transform(imp_X)

    test_cases.append({
        "name": "simple_imputer_median",
        "category": "simple_imputer",
        "input": {"X": _a(imp_X), "strategy": "median"},
        "expected": {
            "transformed": _a(imp_median_Xt),
            "statistics": _a(imp_median.statistics_),
        }
    })

    # Constant strategy
    imp_const = SklearnImputer(strategy='constant', fill_value=-1.0)
    imp_const_Xt = imp_const.fit_transform(imp_X)

    test_cases.append({
        "name": "simple_imputer_constant",
        "category": "simple_imputer",
        "input": {"X": _a(imp_X), "strategy": "constant", "fill_value": -1.0},
        "expected": {
            "transformed": _a(imp_const_Xt),
        }
    })

    # =========================================================================
    # QuantileTransformer
    # =========================================================================

    from sklearn.preprocessing import QuantileTransformer as SklearnQT

    qt_X = np.array([[float(i)] for i in range(50)])
    qt = SklearnQT(n_quantiles=20, output_distribution='uniform')
    qt_Xt = qt.fit_transform(qt_X)

    test_cases.append({
        "name": "quantile_transformer_uniform",
        "category": "quantile_transformer",
        "input": {"X": _a(qt_X), "n_quantiles": 20},
        "expected": {
            "transformed": _a(qt_Xt),
        }
    })

    # =========================================================================
    # PowerTransformer
    # =========================================================================

    from sklearn.preprocessing import PowerTransformer as SklearnPT

    pt_X = np.array([[1, 10], [2, 20], [3, 30], [5, 50], [10, 100], [20, 200]])
    pt = SklearnPT(method='yeo-johnson')
    pt_Xt = pt.fit_transform(pt_X)

    test_cases.append({
        "name": "power_transformer_yeo_johnson",
        "category": "power_transformer",
        "input": {"X": _a(pt_X)},
        "expected": {
            "transformed": _a(pt_Xt),
            "lambdas": _a(pt.lambdas_),
        }
    })

    # =========================================================================
    # Normalizer
    # =========================================================================

    from sklearn.preprocessing import Normalizer as SklearnNorm

    norm_X = np.array([[3.0, 4.0, 0.0], [1.0, 0.0, 0.0], [0.0, -2.0, 5.0]])

    for norm_type in ['l2', 'l1', 'max']:
        norm = SklearnNorm(norm=norm_type)
        norm_Xt = norm.fit_transform(norm_X)
        test_cases.append({
            "name": "normalizer_" + norm_type,
            "category": "normalizer",
            "input": {"X": _a(norm_X), "norm": norm_type},
            "expected": {
                "transformed": _a(norm_Xt),
            }
        })

    # =========================================================================
    # PolynomialFeatures
    # =========================================================================

    from sklearn.preprocessing import PolynomialFeatures as SklearnPF

    pf_X = np.array([[2.0, 3.0], [4.0, 5.0]])
    pf = SklearnPF(degree=2, include_bias=True, interaction_only=False)
    pf_Xt = pf.fit_transform(pf_X)

    test_cases.append({
        "name": "polynomial_features_degree2",
        "category": "polynomial_features",
        "input": {"X": _a(pf_X)},
        "expected": {
            "transformed": _a(pf_Xt),
            "n_output_features": pf_Xt.shape[1],
            "feature_names": list(pf.get_feature_names_out()),
        }
    })

    # =========================================================================
    # KBinsDiscretizer
    # =========================================================================

    from sklearn.preprocessing import KBinsDiscretizer as SklearnKBD

    kbd_X = np.array([[1], [2], [3], [4], [5], [6]])
    kbd = SklearnKBD(n_bins=3, encode='ordinal', strategy='uniform')
    kbd_Xt = kbd.fit_transform(kbd_X)

    test_cases.append({
        "name": "kbins_discretizer_uniform",
        "category": "kbins_discretizer",
        "input": {"X": _a(kbd_X), "n_bins": 3},
        "expected": {
            "transformed": _a(kbd_Xt),
        }
    })

    # =========================================================================
    # VarianceThreshold
    # =========================================================================

    from sklearn.feature_selection import VarianceThreshold as SklearnVT

    vt_X = np.array([
        [1.0, 5.0, 10.0],
        [2.0, 5.0, 20.0],
        [3.0, 5.0, 30.0],
        [4.0, 5.0, 40.0],
    ])
    vt = SklearnVT(threshold=0)
    vt_Xt = vt.fit_transform(vt_X)

    test_cases.append({
        "name": "variance_threshold",
        "category": "variance_threshold",
        "input": {"X": _a(vt_X), "threshold": 0},
        "expected": {
            "transformed": _a(vt_Xt),
            "variances": _a(vt.variances_),
            "n_output_features": vt_Xt.shape[1],
        }
    })

    # =========================================================================
    # SelectKBest (f_classif)
    # =========================================================================

    from sklearn.feature_selection import SelectKBest as SklearnSKB
    from sklearn.feature_selection import f_classif as sklearn_f_classif

    skb_X = np.array([
        [1, 0.5, 10],
        [2, 0.3, 20],
        [3, 0.7, 30],
        [10, 0.4, 100],
        [11, 0.6, 110],
        [12, 0.2, 120],
    ], dtype=float)
    skb_y = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    skb = SklearnSKB(score_func=sklearn_f_classif, k=2)
    skb_Xt = skb.fit_transform(skb_X, skb_y)

    test_cases.append({
        "name": "select_k_best_f_classif",
        "category": "select_k_best",
        "input": {"X": _a(skb_X), "y": _a(skb_y), "k": 2},
        "expected": {
            "transformed": _a(skb_Xt),
            "scores": _a(skb.scores_),
            "support": _a(skb.get_support()),
            "n_output_features": skb_Xt.shape[1],
        }
    })

    # =========================================================================
    # CountVectorizer (text)
    # =========================================================================

    from sklearn.feature_extraction.text import CountVectorizer as SklearnCV

    cv_docs = ["cat dog", "cat cat dog", "dog fish"]
    cv = SklearnCV()
    cv_Xt = cv.fit_transform(cv_docs).toarray()

    test_cases.append({
        "name": "count_vectorizer",
        "category": "count_vectorizer",
        "input": {"docs": cv_docs},
        "expected": {
            "transformed": _a(cv_Xt),
            "vocabulary": {k: int(v) for k, v in cv.vocabulary_.items()},
            "n_features": cv_Xt.shape[1],
        }
    })

    # =========================================================================
    # TfidfVectorizer (text)
    # =========================================================================

    from sklearn.feature_extraction.text import TfidfVectorizer as SklearnTV

    tv_docs = ["cat dog", "cat cat dog", "dog fish"]
    tv = SklearnTV()
    tv_Xt = tv.fit_transform(tv_docs).toarray()

    test_cases.append({
        "name": "tfidf_vectorizer",
        "category": "tfidf_vectorizer",
        "input": {"docs": tv_docs},
        "expected": {
            "transformed": _a(tv_Xt),
            "vocabulary": {k: int(v) for k, v in tv.vocabulary_.items()},
            "idf": _a(tv.idf_),
            "n_features": tv_Xt.shape[1],
        }
    })

    # =========================================================================
    # HashingVectorizer (text) — shape-only comparison (different hash)
    # =========================================================================

    from sklearn.feature_extraction.text import HashingVectorizer as SklearnHV

    hv_docs = ["cat dog", "cat cat dog", "dog fish"]
    hv = SklearnHV(n_features=100, norm=None, alternate_sign=False)
    hv_Xt = hv.transform(hv_docs).toarray()

    test_cases.append({
        "name": "hashing_vectorizer",
        "category": "hashing_vectorizer",
        "input": {"docs": hv_docs, "n_features": 100},
        "expected": {
            "shape": list(hv_Xt.shape),
            "n_nonzero_per_row": [int(np.count_nonzero(hv_Xt[i])) for i in range(len(hv_docs))],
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
