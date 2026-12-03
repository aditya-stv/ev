"""Data-layer invariants. Skipped automatically when the CICEV2023 cache is not present."""
import numpy as np
import pytest

from amtead.data.cicev2023 import DEFAULT_ROOT, load_traces
from amtead.data.splits import ATTACK_TYPES, chrono_all, gaussian_holdout, leave_one_attack_type_out, leave_one_host_out
from amtead.data.windows import make_windows, window_trace
from amtead.features.v2 import FEATURE_NAMES, ContextScaler, extract

import os
have_data = os.path.exists(DEFAULT_ROOT)


def test_window_trace_inside_range():
    s = window_trace(200, 25, 5, 120, 160)
    assert len(s) > 0
    assert s.min() >= 120 and (s + 25).max() <= 160


def test_extract_shape_and_determinism():
    rng = np.random.default_rng(0)
    W = rng.lognormal(10, 1, size=(50, 25, 3))
    F1, F2 = extract(W), extract(W)
    assert F1.shape == (50, len(FEATURE_NAMES)) == (50, 46)
    assert np.isfinite(F1).all()
    np.testing.assert_array_equal(F1, F2)


def test_extract_ratio_features_scale_free():
    rng = np.random.default_rng(1)
    W = rng.lognormal(10, 1, size=(20, 25, 3))
    F1, F2 = extract(W), extract(W * 7.0)
    idx = [FEATURE_NAMES.index(n) for n in ("ipc_mean", "bpi_mean", "corr_cyc_ins", "cv_cyc", "skew_ins")]
    np.testing.assert_allclose(F1[:, idx], F2[:, idx], rtol=1e-6, atol=1e-9)


def test_context_scaler_roundtrip():
    rng = np.random.default_rng(2)
    F = rng.normal(size=(200, 46))
    hosts = np.array(["a"] * 100 + ["b"] * 100)
    sc = ContextScaler("per_host").fit(F, hosts)
    sc2 = ContextScaler.from_state(sc.state())
    np.testing.assert_allclose(sc.transform(F, hosts), sc2.transform(F, hosts))


@pytest.fixture(scope="module")
def traces():
    if not have_data:
        pytest.skip("CICEV2023 cache not available")
    tr, rep = load_traces()
    return tr, rep


def test_conflicts_excluded(traces):
    tr, rep = traces
    assert rep["n_files"] == 32
    assert len(rep["label_conflicts"]) == 2
    fps = {}
    for t in tr:
        key = t.data[:200].tobytes()
        assert key not in fps or fps[key] == t.label
        fps[key] = t.label


def _ranges_disjoint(split):
    by_trace = {}
    for part in ("ref", "cal", "test", "train"):
        ws = split.get(part)
        if ws is None or len(ws.y) == 0:
            continue
        for ti, s, e in zip(ws.trace_idx, ws.start, ws.end):
            by_trace.setdefault(ti, {}).setdefault(part, []).append((s, e))
    for ti, parts in by_trace.items():
        spans = {p: (min(a for a, _ in v), max(b for _, b in v)) for p, v in parts.items()}
        if "train" in spans and "ref" in spans and spans["train"] == spans["ref"]:
            spans.pop("ref")          # ref may alias train in some protocols
        items = sorted(spans.items(), key=lambda kv: kv[1][0])
        for (p1, (a1, b1)), (p2, (a2, b2)) in zip(items, items[1:]):
            if p1 in ("train", "ref") and p2 in ("train", "ref"):
                continue
            assert b1 <= a2, f"trace {ti}: {p1} {a1}-{b1} overlaps {p2} {a2}-{b2}"


@pytest.mark.parametrize("proto", ["chrono", "loato", "gauss", "loho"])
def test_splits_no_overlap(traces, proto):
    tr, _ = traces
    if proto == "chrono":
        sp = chrono_all(tr)
    elif proto == "loato":
        sp = leave_one_attack_type_out(tr, ATTACK_TYPES[0])
    elif proto == "gauss":
        sp = gaussian_holdout(tr)
    else:
        sp = leave_one_host_out(tr, sorted({t.host for t in tr})[0])
    assert sp["train"].y.sum() == 0, "one-class training set must be normal only"
    assert sp["cal"].y.sum() == 0, "calibration set must be normal only"
    assert 0 < sp["test"].y.mean() < 1
    _ranges_disjoint(sp)


def test_windows_cover_expected(traces):
    tr, _ = traces
    ws = make_windows(tr[:3], 25, 5)
    assert ws.X.shape[1:] == (25, 3)
    assert set(np.unique(ws.trace_idx)) <= {0, 1, 2}
