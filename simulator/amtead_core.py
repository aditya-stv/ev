"""
AMTEAD Core Definitions
=======================
Single source of truth shared by the dataset builder, the inference engine
and the server, so every number shown in the simulator follows the paper:

  * 48 features in the exact order produced by code/advanced_features.py,
    grouped into the paper's seven categories (Sec. III-C).
  * Ensemble fusion  s_ens = w1 * s_SVDD + w2 * s_CAE  (Eq. 3) on min-max
    normalised component scores, decision threshold tau from validation.
  * Confidence in [0, 1] and the 5-tier graduated mitigation (Sec. III-E):
        ALLOW        conf < 0.20
        MONITOR      0.20 - 0.40
        THROTTLE_25  0.40 - 0.60   (rate limit to 75 % capacity)
        THROTTLE_75  0.60 - 0.80   (rate limit to 25 % capacity)
        BLOCK        conf > 0.80
"""

import math

METRICS = ("cycles", "instructions", "branches")

# Order mirrors AdvancedFeatureExtractor.extract_features (dict insertion order).
_FEATURE_SPEC = [
    ("mean", "Basic Statistics"),
    ("std", "Basic Statistics"),
    ("iqr", "Robust Statistics"),
    ("entropy", "Information Theory"),
    ("cv", "Distribution Shape"),
    ("kurt", "Distribution Shape"),
    ("skew", "Distribution Shape"),
    ("ar1", "Time Series"),
]
_CORR_NAMES = ["corr_cycles_instructions", "corr_cycles_branches", "corr_instructions_branches"]


def _build_feature_table():
    names, cats = [], []
    for prefix, cat in _FEATURE_SPEC:
        for m in METRICS:
            names.append(f"{prefix}_{m}")
            cats.append(cat)
    for n in _CORR_NAMES:
        names.append(n)
        cats.append("Time Series")
    for m in METRICS:
        names += [f"roc_mean_{m}", f"roc_std_{m}"]
        cats += ["Rate of Change", "Rate of Change"]
    for m in METRICS:
        names.append(f"kl_div_{m}")
        cats.append("Information Theory")
    for m in METRICS:
        names += [f"fft_dominant_{m}", f"fft_energy_{m}", f"fft_low_band_{m}", f"fft_high_band_{m}"]
        cats += ["Frequency Domain"] * 4
    return names, cats


FEATURE_NAMES, FEATURE_CATEGORIES = _build_feature_table()
assert len(FEATURE_NAMES) == 48

# Paper Sec. III-E
TIERS = ["ALLOW", "MONITOR", "THROTTLE_25", "THROTTLE_75", "BLOCK"]
TIER_EDGES = [0.20, 0.40, 0.60, 0.80]
TIER_CAPACITY = {"ALLOW": 100, "MONITOR": 100, "THROTTLE_25": 75, "THROTTLE_75": 25, "BLOCK": 0}
TIER_DESCRIPTION = {
    "ALLOW": "Pass traffic unchanged",
    "MONITOR": "Log for analysis, allow passage",
    "THROTTLE_25": "Rate limit to 75% capacity",
    "THROTTLE_75": "Rate limit to 25% capacity",
    "BLOCK": "Drop all packets",
}

# Confidence calibration: conf = 1 - BASE ** (s_ens / tau).
# BASE = 0.8 places the decision threshold tau exactly on the ALLOW/MONITOR
# boundary (conf(tau) = 0.20), so ALLOW <=> predicted normal, and every
# further tier needs a progressively larger multiple of tau
# (MONITOR > 1.0 tau, THROTTLE_25 > 2.29 tau, THROTTLE_75 > 4.11 tau, BLOCK > 7.21 tau).
CONF_BASE = 0.8
CONFIDENCE_FORMULA = "conf = 1 - 0.8^(s_ens / tau)"


def normalise(raw, lo, hi):
    return (raw - lo) / (hi - lo + 1e-10)


def fuse(svdd_norm, cae_norm, w_svdd, w_cae):
    return w_svdd * svdd_norm + w_cae * cae_norm


def confidence(score, tau):
    return 1.0 - CONF_BASE ** (max(score, 0.0) / tau)


def tier_for(conf):
    for edge, tier in zip(TIER_EDGES, TIERS):
        if conf < edge:
            return tier
    return "BLOCK"


def tier_score_multiple(edge):
    """Score multiple of tau at which a confidence edge is crossed."""
    return math.log(1.0 - edge) / math.log(CONF_BASE)


def mitigate(score, tau):
    conf = confidence(score, tau)
    tier = tier_for(conf)
    return {
        "confidence": conf,
        "mitigation_action": tier,
        "capacity_pct": TIER_CAPACITY[tier],
        "mitigation_reason": TIER_DESCRIPTION[tier],
    }


def station_role(station_id):
    return "Grid Server" if station_id.upper().startswith("GS") else "Charging Station"
