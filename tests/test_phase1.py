"""Sanity tests for Phase I.  Each core function is checked against a value
that can be worked out by hand."""
import math
import numpy as np
import pandas as pd
import pytest

from phase1_data import (FEATURES, TARGET, generate_synthetic_rtl_data,
                         path_delay_ns, timing_slack_ns)
from phase1_train_eval import error_percentage, train_and_evaluate
from phase1_xai import shap_importance


def test_period_conversion():
    # 100 MHz -> 10 ns period, 500 MHz -> 2 ns period
    assert timing_slack_ns(100, 0.0) == pytest.approx(10.0)
    assert timing_slack_ns(500, 0.0) == pytest.approx(2.0)


def test_slack_known_value():
    # depth 20, fan-out 2, 1000 gates, no noise:
    # delay = 20*0.05*2 + 0.1*ln(1000) = 2.0 + 0.690776 ; period at 500 MHz = 2 ns
    d = path_delay_ns(20, 2.0, 1000, 0.0)
    assert d == pytest.approx(2.0 + 0.1 * math.log(1000))
    assert timing_slack_ns(500, d) == pytest.approx(-0.1 * math.log(1000))


def test_dataset_shape_ranges_and_seed():
    df = generate_synthetic_rtl_data(2000, seed=42)
    assert df.shape == (2000, 6) and list(df.columns) == FEATURES + [TARGET]
    assert df.max_logic_depth.between(5, 49).all()
    assert df.avg_fanout.between(1.0, 5.0).all()
    assert set(df.clock_freq_mhz) == {100, 200, 300, 400, 500}
    pd.testing.assert_frame_equal(df, generate_synthetic_rtl_data(2000, seed=42))


def test_error_percentage_known_value():
    y = pd.Series([-10.0, 10.0])            # range = 20 ns
    assert error_percentage(0.5, y) == pytest.approx(2.5)


@pytest.fixture(scope="module")
def trained():
    return train_and_evaluate()


def test_split_sizes_and_quality(trained):
    _, (X_tr, X_te, _, _), _, m = trained
    assert (len(X_tr), len(X_te)) == (1600, 400)
    # Loose sanity bound only (the exact values are reported in the README).
    assert m["r2"] > 0.95 and m["error_pct_mae_over_range"] < 10


def test_shap_additivity(trained):
    """SHAP 'efficiency' property: base value + sum of SHAP values = prediction."""
    import shap
    model, (_, X_te, _, _), _, _ = trained
    ex = shap.TreeExplainer(model)
    X = X_te.iloc[:20]
    sv = ex.shap_values(X)
    base = float(np.ravel(ex.expected_value)[0])
    np.testing.assert_allclose(sv.sum(axis=1) + base, model.predict(X), atol=1e-6)


def test_shap_ranks_clock_first(trained):
    model, (_, X_te, _, _), _, _ = trained
    imp, _ = shap_importance(model, X_te)
    ranked = sorted(imp, key=imp.get, reverse=True)
    assert ranked[0] == "clock_freq_mhz" and ranked[1] == "max_logic_depth"
