"""Leakage-free evaluation protocols.

Every protocol returns windows built from disjoint *sample ranges* of each trace, so no raw sample
can appear in two splits. Roles:

* ``train``     normal windows used to fit detectors
* ``cal``       normal windows used for score standardisation and label-free thresholds
* ``ref``       normal windows used for per-host reference statistics (context)
* ``sup_train`` labelled windows, only for the supervised upper bound / semi-supervised variant
* ``test``      evaluation windows (both labels)
"""
from __future__ import annotations

from .windows import make_windows

TRAIN, CAL, TEST = (0.0, 0.6), (0.6, 0.8), (0.8, 1.0)


def _ranges(traces, pick, frac):
    return {i: frac for i, t in enumerate(traces) if pick(t)}


def _build(traces, spec, length, stride):
    return {k: make_windows(traces, length, stride, ranges=_ranges(traces, p, f))
            for k, (p, f) in spec.items()}


def chrono_all(traces, length=25, stride=5):
    """All scenarios. Train on the first 60 % of every normal trace, calibrate on the next 20 %,
    test on the last 20 % of every trace."""
    n = lambda t: t.label == 0
    a = lambda t: True
    return _build(traces, {"train": (n, TRAIN), "cal": (n, CAL), "ref": (n, TRAIN),
                           "sup_train": (a, TRAIN), "test": (a, TEST)}, length, stride)


def leave_one_attack_type_out(traces, held_out, length=25, stride=5):
    """Zero-day test: the held-out attack folder (its normal and attack runs) is never seen."""
    seen = lambda t: t.attack_type != held_out
    n = lambda t: seen(t) and t.label == 0
    return _build(traces, {"train": (n, TRAIN), "cal": (n, CAL), "ref": (n, TRAIN),
                           "sup_train": (seen, TRAIN),
                           "test": (lambda t: not seen(t), (0.0, 1.0))}, length, stride)


def gaussian_holdout(traces, length=25, stride=5):
    """Smart-attacker / benign-surge test: fit only on Gaussian_Off runs, test on Gaussian_On runs."""
    off = lambda t: t.gaussian == "Gaussian_Off"
    n = lambda t: off(t) and t.label == 0
    return _build(traces, {"train": (n, TRAIN), "cal": (n, CAL), "ref": (n, TRAIN),
                           "sup_train": (off, TRAIN),
                           "test": (lambda t: not off(t), (0.0, 1.0))}, length, stride)


def leave_one_host_out(traces, held_out, length=25, stride=5):
    """New-host onboarding: models never see the held-out host, except its first 20 % of normal
    data as a reference profile and the next 20 % for calibration."""
    other = lambda t: t.host != held_out
    n_other = lambda t: other(t) and t.label == 0
    n_new = lambda t: (not other(t)) and t.label == 0
    out = _build(traces, {"train": (n_other, TRAIN), "sup_train": (other, TRAIN),
                          "test": (lambda t: not other(t), (0.4, 1.0))}, length, stride)
    from .windows import WindowSet
    import numpy as np
    cal_o = make_windows(traces, length, stride, _ranges(traces, n_other, CAL))
    ref_n = make_windows(traces, length, stride, _ranges(traces, n_new, (0.0, 0.2)))
    cal_n = make_windows(traces, length, stride, _ranges(traces, n_new, (0.2, 0.4)))
    cat = lambda a, b: WindowSet(**{f: np.concatenate([getattr(a, f), getattr(b, f)])
                                    for f in WindowSet.__dataclass_fields__})
    out["cal"] = cat(cal_o, cal_n)
    ref_o = make_windows(traces, length, stride, _ranges(traces, n_other, TRAIN))
    out["ref"] = cat(ref_o, ref_n)
    return out


ATTACK_TYPES = ("Correct_ID", "Wrong_ID", "Wrong_EV_TS", "Wrong_CS_TS")
