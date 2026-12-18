"""safetab: leakage-safe validation for tabular machine learning."""

from safetab.audit import audit_columns
from safetab.compare import cv_table, gain_is_real
from safetab.decision import bayes_threshold, best_threshold, calibration_table
from safetab.diagnostics import group_ablation, slice_errors
from safetab.encoding import oof_target_encode
from safetab.features import cross_sectional_rank, past_only_features
from safetab.shift import adversarial_auc, drifting_columns
from safetab.splits import make_splits

__version__ = "0.1.0"

__all__ = [
    "adversarial_auc",
    "audit_columns",
    "bayes_threshold",
    "best_threshold",
    "calibration_table",
    "cross_sectional_rank",
    "cv_table",
    "drifting_columns",
    "gain_is_real",
    "group_ablation",
    "make_splits",
    "oof_target_encode",
    "past_only_features",
    "slice_errors",
]
