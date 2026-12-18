"""Simulated case studies with known ground truth, plus one real dataset (downloaded on demand)."""

from safetab.datasets._case import SimulatedCase
from safetab.datasets.audit_table import planted_problems_table
from safetab.datasets.demand import store_demand
from safetab.datasets.houses import houses
from safetab.datasets.loans import loan_applications
from safetab.datasets.signals import stock_panel
from safetab.datasets.telco import telco_churn

__all__ = [
    "SimulatedCase",
    "houses",
    "loan_applications",
    "planted_problems_table",
    "stock_panel",
    "store_demand",
    "telco_churn",
]
