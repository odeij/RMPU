"""
RMPU Safety Gate Implementation

Implements the safe-by-construction update mechanism:
1. Check if update improves corrected region by ≥ δ
2. Check if update degrades anchor regions by ≤ ε
3. If unsafe → shrink step (backtrack and retry smaller updates)
4. If still unsafe → projection step (enforce constraints directly)
"""

import torch
import torch.nn.functional as F
import time
from typing import Tuple, Dict, Optional
import numpy as np

from .projection import project_to_safe_region
from .metrics import compute_region_iou


class RMPUSafetyGate:
    """
    Region-Monotone Projected Updates Safety Gate.

    Ensures that every update either:
    - Improves the corrected region by ≥ δ AND preserves anchors within ε
    - OR is rejected/projected to satisfy constraints
    """

    def __init__(self, delta: float = 0.01, epsilon: float = 0.001,
                 max_shrink_steps: int = 5, shrink_factor: float = 0.5,
                 learning_rate: float = 0.01):
        """
        Initialize RMPU safety gate.

        Args:
            delta: Minimum improvement threshold for corrected region
            epsilon: Maximum degradation allowed for anchor regions
            max_shrink_steps: Maximum number of shrink attempts
            shrink_factor: Factor to reduce step size when shrinking
            learning_rate: Base learning rate for updates
        """
        self.delta = delta
        self.epsilon = epsilon
        self.max_shrink_steps = max_shrink_steps
        self.shrink_factor = shrink_factor
        self.learning_rate = learning_rate

    def compute_ce_loss(self, logits: torch.Tensor, target: int,
                        mask: torch.Tensor) -> torch.Tensor:
        """
        Compute Cross-Entropy loss for corrected region.

        Args:
            logits: (N, C) predicted logits
            target: Target class label
            mask: (N,) boolean mask for region of interest

        Returns:
            loss: Scalar CE loss
        """
        if mask.sum() == 0:
            return torch.tensor(0.0, device=logits.device)

        # Get logits for masked region
        region_logits = logits[mask]
        targets = torch.full((mask.sum(),), target, dtype=torch.long,
                            device=logits.device)

        return F.cross_entropy(region_logits, targets)

    def compute_kl_loss(self, logits_new: torch.Tensor,
                       logits_old: torch.Tensor,
                       mask: torch.Tensor) -> torch.Tensor:
        """
        Compute KL divergence for anchor regions (regularization).

        Args:
            logits_new: (N, C) new predicted logits
            logits_old: (N, C) old predicted logits
            mask: (N,) boolean mask for anchor region

        Returns:
            loss: Scalar KL divergence
        """
        if mask.sum() == 0:
            return torch.tensor(0.0, device=logits_new.device)

        # Get probabilities for masked region
        probs_new = F.softmax(logits_new[mask], dim=-1)
        probs_old = F.softmax(logits_old[mask], dim=-1)

        # KL(old || new) - we want to stay close to old distribution
        kl = F.kl_div(probs_new.log(), probs_old, reduction='batchmean')

        return kl

    def compute_gradient_update(self, model: torch.nn.Module,
                               points: torch.Tensor,
                               correction_mask: torch.Tensor,
                               correction_label: int,
                               anchor_masks: Dict[int, torch.Tensor],
                               logits_old: torch.Tensor,
                               step_size: float) -> torch.Tensor:
        """
        Compute gradient-based update with CE + KL losses.

        Args:
            model: Segmentation model
            points: (N, 3) point coordinates
            correction_mask: (N,) mask for corrected region
            correction_label: Target label for correction
            anchor_masks: Dict of {label: mask} for anchor regions
            logits_old: (N, C) old logits before update
            step_size: Current step size (after shrinking)

        Returns:
            logits_new: (N, C) updated logits
        """
        # Enable gradients
        points_grad = points.detach().clone().requires_grad_(False)
        logits_new = model(points_grad)

        # Compute CE loss for correction
        ce_loss = self.compute_ce_loss(logits_new, correction_label,
                                       correction_mask)

        # Compute KL loss for anchors
        kl_loss = torch.tensor(0.0, device=logits_new.device)
        for anchor_mask in anchor_masks.values():
            kl_loss += self.compute_kl_loss(logits_new, logits_old, anchor_mask)

        # Total loss: CE for correction + KL for anchors
        total_loss = ce_loss + kl_loss

        # Compute gradients
        model.zero_grad()
        total_loss.backward()

        # Apply gradient update with current step size
        with torch.no_grad():
            for param in model.parameters():
                if param.grad is not None:
                    param.data -= step_size * param.grad

            # Get updated logits
            logits_new = model(points)

        return logits_new

    def check_safety(self, logits_old: torch.Tensor,
                    logits_new: torch.Tensor,
                    correction_mask: torch.Tensor,
                    correction_label: int,
                    anchor_masks: Dict[int, torch.Tensor],
                    gt_labels: Optional[torch.Tensor] = None) -> Tuple[bool, Dict]:
        """
        Check if update satisfies safety constraints.

        Args:
            logits_old: (N, C) old logits
            logits_new: (N, C) new logits
            correction_mask: (N,) mask for corrected region
            correction_label: Target label for correction
            anchor_masks: Dict of {label: mask} for anchor regions
            gt_labels: Optional (N,) ground truth labels for metrics

        Returns:
            is_safe: Whether update satisfies constraints
            metrics: Dict of safety metrics
        """
        # Get predictions
        preds_old = torch.argmax(logits_old, dim=-1)
        preds_new = torch.argmax(logits_new, dim=-1)

        # Check improvement in corrected region
        if correction_mask.sum() > 0:
            # IoU improvement
            iou_old = compute_region_iou(preds_old, correction_label,
                                         correction_mask, gt_labels)
            iou_new = compute_region_iou(preds_new, correction_label,
                                         correction_mask, gt_labels)
            improvement = iou_new - iou_old
        else:
            improvement = 0.0
            iou_old = iou_new = 0.0

        # Check degradation in anchor regions
        max_degradation = 0.0
        anchor_metrics = {}

        for label, anchor_mask in anchor_masks.items():
            if anchor_mask.sum() > 0:
                iou_old_anchor = compute_region_iou(preds_old, label,
                                                    anchor_mask, gt_labels)
                iou_new_anchor = compute_region_iou(preds_new, label,
                                                    anchor_mask, gt_labels)
                degradation = iou_old_anchor - iou_new_anchor
                max_degradation = max(max_degradation, degradation)

                anchor_metrics[f'anchor_{label}_iou_old'] = iou_old_anchor
                anchor_metrics[f'anchor_{label}_iou_new'] = iou_new_anchor
                anchor_metrics[f'anchor_{label}_deg'] = degradation

        # Safety conditions
        sufficient_improvement = improvement >= self.delta
        acceptable_degradation = max_degradation <= self.epsilon
        is_safe = sufficient_improvement and acceptable_degradation

        metrics = {
            'is_safe': is_safe,
            'improvement': improvement,
            'max_degradation': max_degradation,
            'correction_iou_old': iou_old,
            'correction_iou_new': iou_new,
            'sufficient_improvement': sufficient_improvement,
            'acceptable_degradation': acceptable_degradation,
            **anchor_metrics
        }

        return is_safe, metrics

    def apply_update(self, model: torch.nn.Module,
                    points: torch.Tensor,
                    correction_mask: torch.Tensor,
                    correction_label: int,
                    anchor_masks: Dict[int, torch.Tensor],
                    gt_labels: Optional[torch.Tensor] = None) -> Dict:
        """
        Apply RMPU-safe update with shrink and projection.

        Args:
            model: Segmentation model
            points: (N, 3) point coordinates
            correction_mask: (N,) mask for corrected region
            correction_label: Target label for correction
            anchor_masks: Dict of {label: mask} for anchor regions
            gt_labels: Optional (N,) ground truth labels

        Returns:
            result: Dict with update results and metrics
        """
        start_time = time.time()

        # Get initial logits
        with torch.no_grad():
            logits_old = model(points)

        # Save model state for rollback
        model_state = {k: v.clone() for k, v in model.state_dict().items()}

        # Try shrink steps
        step_size = self.learning_rate
        best_metrics = None
        update_committed = False

        for shrink_step in range(self.max_shrink_steps):
            # Restore model state
            model.load_state_dict(model_state)

            # Compute update with current step size
            logits_new = self.compute_gradient_update(
                model, points, correction_mask, correction_label,
                anchor_masks, logits_old, step_size
            )

            # Check safety
            is_safe, metrics = self.check_safety(
                logits_old, logits_new, correction_mask, correction_label,
                anchor_masks, gt_labels
            )

            metrics['shrink_step'] = shrink_step
            metrics['step_size'] = step_size

            if is_safe:
                # Accept update
                update_committed = True
                best_metrics = metrics
                break
            else:
                # Shrink step size
                best_metrics = metrics
                step_size *= self.shrink_factor

        # If still unsafe after shrinking, try projection
        if not update_committed:
            # Restore model state
            model.load_state_dict(model_state)

            # Apply projection
            logits_proj = project_to_safe_region(
                logits_old, correction_mask, correction_label,
                anchor_masks, self.delta, self.epsilon
            )

            # Check if projection is safe
            is_safe_proj, metrics_proj = self.check_safety(
                logits_old, logits_proj, correction_mask, correction_label,
                anchor_masks, gt_labels
            )

            metrics_proj['projection_used'] = True
            metrics_proj['shrink_step'] = self.max_shrink_steps

            if is_safe_proj:
                # Apply projected logits (would need a way to set model output)
                # For now, we reject the update
                update_committed = False
                best_metrics = metrics_proj
            else:
                # Reject update entirely
                update_committed = False
                best_metrics['projection_used'] = True

        # If not committed, rollback
        if not update_committed:
            model.load_state_dict(model_state)

        latency = (time.time() - start_time) * 1000  # ms

        result = {
            'committed': update_committed,
            'latency_ms': latency,
            'metrics': best_metrics
        }

        return result


if __name__ == "__main__":
    # Test safety gate
    print("Testing RMPU Safety Gate...")

    from ..models.simple_segmenter import SimplePointSegmenter

    # Create dummy data
    model = SimplePointSegmenter(input_dim=3, hidden_dim=32, num_classes=3)
    points = torch.randn(100, 3)
    correction_mask = torch.zeros(100, dtype=torch.bool)
    correction_mask[20:40] = True
    correction_label = 1
    anchor_masks = {
        0: torch.zeros(100, dtype=torch.bool),
        2: torch.zeros(100, dtype=torch.bool)
    }
    anchor_masks[0][:20] = True
    anchor_masks[2][40:60] = True

    # Create safety gate
    gate = RMPUSafetyGate(delta=0.01, epsilon=0.001)

    # Apply update
    result = gate.apply_update(model, points, correction_mask,
                              correction_label, anchor_masks)

    print(f"Update committed: {result['committed']}")
    print(f"Latency: {result['latency_ms']:.2f} ms")
    print(f"Metrics: {result['metrics']}")
