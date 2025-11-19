"""
Evaluation Metrics for RMPU

- mIoU: Mean Intersection over Union
- ND%: Non-Degradation percentage (anchor stability)
- Latency: Update time in milliseconds
"""

import torch
import numpy as np
from typing import Optional, Dict, List


def compute_iou(pred: torch.Tensor, gt: torch.Tensor,
                num_classes: int) -> torch.Tensor:
    """
    Compute IoU per class.

    Args:
        pred: (N,) predicted labels
        gt: (N,) ground truth labels
        num_classes: Number of classes

    Returns:
        iou: (num_classes,) IoU per class
    """
    iou = torch.zeros(num_classes)

    for cls in range(num_classes):
        pred_mask = (pred == cls)
        gt_mask = (gt == cls)

        intersection = (pred_mask & gt_mask).sum().float()
        union = (pred_mask | gt_mask).sum().float()

        if union > 0:
            iou[cls] = intersection / union
        else:
            iou[cls] = float('nan')  # No instances of this class

    return iou


def compute_miou(pred: torch.Tensor, gt: torch.Tensor,
                 num_classes: int) -> float:
    """
    Compute mean IoU (ignoring NaN classes).

    Args:
        pred: (N,) predicted labels
        gt: (N,) ground truth labels
        num_classes: Number of classes

    Returns:
        miou: Mean IoU across all classes
    """
    iou = compute_iou(pred, gt, num_classes)
    # Ignore NaN values (classes not present)
    valid_iou = iou[~torch.isnan(iou)]

    if len(valid_iou) > 0:
        return valid_iou.mean().item()
    else:
        return 0.0


def compute_region_iou(pred: torch.Tensor, label: int,
                       mask: torch.Tensor,
                       gt: Optional[torch.Tensor] = None) -> float:
    """
    Compute IoU for a specific region and label.

    Args:
        pred: (N,) predicted labels
        label: Target label
        mask: (N,) boolean mask for region of interest
        gt: Optional (N,) ground truth labels (if None, use pred == label)

    Returns:
        iou: IoU for the region
    """
    if mask.sum() == 0:
        return 0.0

    # Get predictions in region
    pred_in_region = pred[mask]

    if gt is not None:
        # Compare with ground truth
        gt_in_region = gt[mask]
        pred_match = (pred_in_region == label)
        gt_match = (gt_in_region == label)

        intersection = (pred_match & gt_match).sum().float()
        union = (pred_match | gt_match).sum().float()
    else:
        # Just check if prediction matches label
        pred_match = (pred_in_region == label)
        intersection = pred_match.sum().float()
        union = mask.sum().float()

    if union > 0:
        return (intersection / union).item()
    else:
        return 0.0


def compute_nd_percentage(anchor_ious: List[float],
                         threshold: float = 0.99) -> float:
    """
    Compute Non-Degradation percentage.

    ND% = percentage of anchor regions that maintain IoU ≥ threshold

    Args:
        anchor_ious: List of anchor IoU values across updates
        threshold: Minimum IoU to consider non-degraded

    Returns:
        nd_pct: Non-degradation percentage (0-100)
    """
    if len(anchor_ious) == 0:
        return 100.0

    non_degraded = sum(1 for iou in anchor_ious if iou >= threshold)
    return (non_degraded / len(anchor_ious)) * 100.0


def compute_auc_clicks(miou_values: List[float],
                      num_clicks: int) -> float:
    """
    Compute Area Under Curve for mIoU vs Clicks.

    Args:
        miou_values: List of mIoU values at each click
        num_clicks: Total number of clicks

    Returns:
        auc: Area under the curve (normalized by num_clicks)
    """
    if len(miou_values) < 2:
        return 0.0

    # Trapezoidal integration
    auc = np.trapz(miou_values, dx=1.0)

    # Normalize by number of clicks
    return auc / num_clicks


class MetricsTracker:
    """Track metrics across multiple updates."""

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        """Reset all tracked metrics."""
        self.miou_history = []
        self.iou_per_class_history = []
        self.anchor_iou_history = []
        self.latency_history = []
        self.committed_history = []
        self.improvement_history = []
        self.degradation_history = []

    def update(self, pred: torch.Tensor, gt: torch.Tensor,
              result: Dict):
        """
        Update metrics with new prediction and result.

        Args:
            pred: (N,) predicted labels
            gt: (N,) ground truth labels
            result: Dict from RMPUSafetyGate.apply_update
        """
        # Compute mIoU
        miou = compute_miou(pred, gt, self.num_classes)
        self.miou_history.append(miou)

        # Compute per-class IoU
        iou_per_class = compute_iou(pred, gt, self.num_classes)
        self.iou_per_class_history.append(iou_per_class.cpu().numpy())

        # Track latency
        self.latency_history.append(result['latency_ms'])

        # Track commitment
        self.committed_history.append(result['committed'])

        # Track improvement and degradation
        metrics = result['metrics']
        self.improvement_history.append(metrics.get('improvement', 0.0))
        self.degradation_history.append(metrics.get('max_degradation', 0.0))

        # Track anchor IoUs
        for key, value in metrics.items():
            if 'anchor' in key and 'iou_new' in key:
                self.anchor_iou_history.append(value)

    def get_summary(self) -> Dict:
        """
        Get summary statistics.

        Returns:
            summary: Dict of summary metrics
        """
        if len(self.miou_history) == 0:
            return {}

        # Check monotonicity
        is_monotonic = all(
            self.miou_history[i] <= self.miou_history[i + 1]
            for i in range(len(self.miou_history) - 1)
        )

        summary = {
            'final_miou': self.miou_history[-1],
            'initial_miou': self.miou_history[0],
            'miou_gain': self.miou_history[-1] - self.miou_history[0],
            'is_monotonic': is_monotonic,
            'num_updates': len(self.miou_history),
            'num_committed': sum(self.committed_history),
            'num_rejected': len(self.committed_history) - sum(self.committed_history),
            'mean_latency_ms': np.mean(self.latency_history),
            'max_latency_ms': np.max(self.latency_history),
            'nd_percentage': compute_nd_percentage(self.anchor_iou_history, threshold=0.99),
            'auc_clicks': compute_auc_clicks(self.miou_history, len(self.miou_history)),
            'mean_improvement': np.mean(self.improvement_history),
            'mean_degradation': np.mean(self.degradation_history),
        }

        return summary

    def print_summary(self):
        """Print summary statistics."""
        summary = self.get_summary()

        if not summary:
            print("No metrics tracked yet.")
            return

        print("\n" + "="*50)
        print("RMPU Metrics Summary")
        print("="*50)
        print(f"Final mIoU: {summary['final_miou']:.4f}")
        print(f"Initial mIoU: {summary['initial_miou']:.4f}")
        print(f"mIoU Gain: {summary['miou_gain']:.4f}")
        print(f"Monotonic: {summary['is_monotonic']}")
        print(f"\nUpdates: {summary['num_updates']}")
        print(f"Committed: {summary['num_committed']}")
        print(f"Rejected: {summary['num_rejected']}")
        print(f"\nMean Latency: {summary['mean_latency_ms']:.2f} ms")
        print(f"Max Latency: {summary['max_latency_ms']:.2f} ms")
        print(f"\nND%: {summary['nd_percentage']:.2f}%")
        print(f"AUC-Clicks: {summary['auc_clicks']:.4f}")
        print("="*50 + "\n")


if __name__ == "__main__":
    # Test metrics
    print("Testing Metrics...")

    pred = torch.tensor([0, 0, 1, 1, 2, 2])
    gt = torch.tensor([0, 0, 1, 2, 2, 2])

    iou = compute_iou(pred, gt, num_classes=3)
    miou = compute_miou(pred, gt, num_classes=3)

    print(f"IoU per class: {iou}")
    print(f"mIoU: {miou:.4f}")

    # Test tracker
    tracker = MetricsTracker(num_classes=3)

    for i in range(5):
        # Simulate improving predictions
        pred_improved = gt.clone()
        # Add some errors
        if i < 4:
            pred_improved[i] = (gt[i] + 1) % 3

        result = {
            'latency_ms': 2.5,
            'committed': True,
            'metrics': {
                'improvement': 0.1,
                'max_degradation': 0.0,
                'anchor_0_iou_new': 0.99,
            }
        }

        tracker.update(pred_improved, gt, result)

    tracker.print_summary()
