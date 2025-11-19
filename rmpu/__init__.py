"""
RMPU: Region-Monotone Projected Updates

Core modules for safe-by-construction interactive segmentation.
"""

from .safety_gate import RMPUSafetyGate
from .projection import project_to_safe_region, soft_project_logits
from .metrics import (
    compute_iou,
    compute_miou,
    compute_region_iou,
    compute_nd_percentage,
    compute_auc_clicks,
    MetricsTracker
)
from .click_simulator import ClickSimulator

__all__ = [
    'RMPUSafetyGate',
    'project_to_safe_region',
    'soft_project_logits',
    'compute_iou',
    'compute_miou',
    'compute_region_iou',
    'compute_nd_percentage',
    'compute_auc_clicks',
    'MetricsTracker',
    'ClickSimulator',
]
