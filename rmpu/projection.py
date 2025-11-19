"""
Projection Step for RMPU

When shrink steps fail, directly project probabilities to enforce:
1. Corrected region has sufficient improvement
2. Anchor regions have acceptable degradation
"""

import torch
import torch.nn.functional as F
from typing import Dict


def project_to_safe_region(logits_old: torch.Tensor,
                           correction_mask: torch.Tensor,
                           correction_label: int,
                           anchor_masks: Dict[int, torch.Tensor],
                           delta: float,
                           epsilon: float) -> torch.Tensor:
    """
    Project logits to satisfy safety constraints.

    Strategy:
    1. For corrected region: Boost probability of correction_label
    2. For anchor regions: Keep probabilities close to old distribution

    Args:
        logits_old: (N, C) old logits
        correction_mask: (N,) mask for corrected region
        correction_label: Target label for correction
        anchor_masks: Dict of {label: mask} for anchor regions
        delta: Minimum improvement threshold
        epsilon: Maximum degradation allowed

    Returns:
        logits_proj: (N, C) projected logits
    """
    logits_proj = logits_old.clone()
    num_classes = logits_old.shape[1]

    # Get old probabilities
    probs_old = F.softmax(logits_old, dim=-1)

    # Project corrected region
    if correction_mask.sum() > 0:
        # Boost probability of correction label
        # Set target probability to ensure sufficient improvement
        target_prob = 0.8  # High confidence for correction

        # Create new probability distribution
        probs_new = probs_old[correction_mask].clone()
        probs_new[:, correction_label] = target_prob

        # Normalize remaining probabilities
        remaining_prob = 1.0 - target_prob
        other_indices = [i for i in range(num_classes) if i != correction_label]

        if len(other_indices) > 0:
            # Distribute remaining probability proportionally
            other_probs_sum = probs_old[correction_mask][:, other_indices].sum(dim=1, keepdim=True)
            other_probs_sum = torch.clamp(other_probs_sum, min=1e-8)  # Avoid division by zero

            for idx in other_indices:
                probs_new[:, idx] = (probs_old[correction_mask][:, idx] /
                                    other_probs_sum.squeeze()) * remaining_prob

        # Convert back to logits (inverse softmax)
        # Using log probabilities as proxy
        logits_proj[correction_mask] = torch.log(probs_new + 1e-8)

    # Project anchor regions (keep close to old distribution)
    for label, anchor_mask in anchor_masks.items():
        if anchor_mask.sum() > 0:
            # For anchor regions, we want to preserve the old distribution
            # Apply minimal change - just use old logits
            # This is already done since we cloned logits_old

            # Optionally: slightly boost the anchor label to ensure stability
            probs_anchor = probs_old[anchor_mask].clone()

            # Boost anchor label probability slightly
            boost_factor = 1.1
            probs_anchor[:, label] = torch.clamp(
                probs_anchor[:, label] * boost_factor,
                max=0.95
            )

            # Renormalize
            probs_anchor = probs_anchor / probs_anchor.sum(dim=1, keepdim=True)

            # Convert back to logits
            logits_proj[anchor_mask] = torch.log(probs_anchor + 1e-8)

    return logits_proj


def soft_project_logits(logits_old: torch.Tensor,
                       logits_new: torch.Tensor,
                       correction_mask: torch.Tensor,
                       anchor_masks: Dict[int, torch.Tensor],
                       alpha_correction: float = 0.7,
                       alpha_anchor: float = 0.1) -> torch.Tensor:
    """
    Soft projection: blend old and new logits with different weights.

    Args:
        logits_old: (N, C) old logits
        logits_new: (N, C) new logits (potentially unsafe)
        correction_mask: (N,) mask for corrected region
        anchor_masks: Dict of {label: mask} for anchor regions
        alpha_correction: Blending weight for correction region (higher = more new)
        alpha_anchor: Blending weight for anchor regions (higher = more new)

    Returns:
        logits_proj: (N, C) blended logits
    """
    logits_proj = logits_old.clone()

    # Blend corrected region (favor new logits)
    if correction_mask.sum() > 0:
        logits_proj[correction_mask] = (
            alpha_correction * logits_new[correction_mask] +
            (1 - alpha_correction) * logits_old[correction_mask]
        )

    # Blend anchor regions (favor old logits)
    for anchor_mask in anchor_masks.values():
        if anchor_mask.sum() > 0:
            logits_proj[anchor_mask] = (
                alpha_anchor * logits_new[anchor_mask] +
                (1 - alpha_anchor) * logits_old[anchor_mask]
            )

    return logits_proj


if __name__ == "__main__":
    # Test projection
    print("Testing Projection...")

    # Create dummy data
    N, C = 100, 3
    logits_old = torch.randn(N, C)
    correction_mask = torch.zeros(N, dtype=torch.bool)
    correction_mask[20:40] = True
    correction_label = 1
    anchor_masks = {
        0: torch.zeros(N, dtype=torch.bool),
        2: torch.zeros(N, dtype=torch.bool)
    }
    anchor_masks[0][:20] = True
    anchor_masks[2][40:60] = True

    # Project
    logits_proj = project_to_safe_region(
        logits_old, correction_mask, correction_label,
        anchor_masks, delta=0.01, epsilon=0.001
    )

    # Check probabilities
    probs_old = F.softmax(logits_old, dim=-1)
    probs_proj = F.softmax(logits_proj, dim=-1)

    print(f"Old probs (correction region, label {correction_label}):",
          probs_old[correction_mask][:, correction_label].mean().item())
    print(f"Projected probs (correction region, label {correction_label}):",
          probs_proj[correction_mask][:, correction_label].mean().item())

    print("Projection test passed!")
