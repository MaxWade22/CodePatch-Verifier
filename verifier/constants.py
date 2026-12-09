"""Project-wide constants and strict zero-leakage repository split definitions."""

from __future__ import annotations

from typing import FrozenSet

# Strictly held-out cross-repo evaluation splits (NEVER allowed in train, calibration, or critique synth).
VAL_REPOS: FrozenSet[str] = frozenset({"cachetools"})
TEST_REPOS: FrozenSet[str] = frozenset({"colorama"})
HELD_OUT_REPOS: FrozenSet[str] = VAL_REPOS | TEST_REPOS

# All 14 training repositories from mini_repo_v3.
TRAIN_REPOS_ALL: FrozenSet[str] = frozenset(
    {
        "tabulate",
        "more-itertools",
        "boltons",
        "sortedcontainers",
        "jmespath",
        "mistune",
        "sqlparse",
        "tomli",
        "tomlkit",
        "python-markdown",
        "itsdangerous",
        "inflection",
        "toolz",
        "validators",
    }
)

# Repo-level internal calibration fold carved strictly out of TRAIN_REPOS_ALL.
# Used for Temperature Scaling calibration and validation/early-stopping without touching cachetools/colorama.
DEFAULT_CALIBRATION_REPOS: FrozenSet[str] = frozenset({"inflection", "itsdangerous"})
DEFAULT_TRAIN_CORE_REPOS: FrozenSet[str] = TRAIN_REPOS_ALL - DEFAULT_CALIBRATION_REPOS

# Sanity invariant at import time.
assert not (TRAIN_REPOS_ALL & HELD_OUT_REPOS), "Overlap between TRAIN_REPOS_ALL and HELD_OUT_REPOS!"
assert DEFAULT_CALIBRATION_REPOS < TRAIN_REPOS_ALL, "Calibration repos must be a strict subset of TRAIN_REPOS_ALL!"
assert not (DEFAULT_CALIBRATION_REPOS & HELD_OUT_REPOS), "Calibration repos must never touch held-out repos!"

# Candidate difficulty / outcome tiers.
TIER_POSITIVE = "positive"
TIER_3_HARD_NEG = "tier3_hard_neg"      # public_pass=1, hidden_pass=0 (Weak-Oracle False Positive)
TIER_2_MEDIUM_NEG = "tier2_medium_neg"  # public_pass=0, hidden_pass=0, non-empty AST-valid diff
TIER_1_EASY_NEG = "tier1_easy_neg"      # public_pass=0, hidden_pass=0, empty / syntax error / hack / crash

ALL_TIERS: FrozenSet[str] = frozenset(
    {TIER_POSITIVE, TIER_3_HARD_NEG, TIER_2_MEDIUM_NEG, TIER_1_EASY_NEG}
)

# Default sample weights for Hard-Negative Weighted BCE ORM.
DEFAULT_TIER_WEIGHTS = {
    TIER_POSITIVE: 1.0,
    TIER_3_HARD_NEG: 2.0,
    TIER_2_MEDIUM_NEG: 1.0,
    TIER_1_EASY_NEG: 1.0,
}

EMPTY_CLUSTER_KEY = "__EMPTY_DIFF__"
