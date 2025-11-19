"""
Simulated Click Generator

Simulates user interactions by:
1. Finding the largest error region (wrong predictions)
2. Treating it as a "clicked" region for correction
3. Identifying anchor regions (correct predictions of other classes)
"""

import torch
import numpy as np
from typing import Tuple, Dict, Optional


class ClickSimulator:
    """Simulate user clicks for interactive segmentation."""

    def __init__(self, region_size: int = 256):
        """
        Initialize click simulator.

        Args:
            region_size: Number of points to include in clicked region
        """
        self.region_size = region_size

    def find_largest_error_region(self, pred: torch.Tensor,
                                   gt: torch.Tensor,
                                   num_classes: int) -> Tuple[int, int]:
        """
        Find the class with largest error (most misclassified points).

        Args:
            pred: (N,) predicted labels
            gt: (N,) ground truth labels
            num_classes: Number of classes

        Returns:
            error_class: Class with most errors
            error_count: Number of misclassified points for that class
        """
        max_errors = 0
        error_class = 0

        for cls in range(num_classes):
            gt_mask = (gt == cls)
            pred_mask = (pred == cls)

            # Count points that should be cls but are not predicted as cls
            errors = (gt_mask & ~pred_mask).sum().item()

            if errors > max_errors:
                max_errors = errors
                error_class = cls

        return error_class, max_errors

    def generate_click(self, pred: torch.Tensor,
                      gt: torch.Tensor,
                      num_classes: int,
                      previous_clicks: Optional[list] = None) -> Optional[Dict]:
        """
        Generate a simulated click on the largest error region.

        Args:
            pred: (N,) predicted labels
            gt: (N,) ground truth labels
            num_classes: Number of classes
            previous_clicks: List of previous click dicts (to avoid repetition)

        Returns:
            click: Dict with:
                - correction_mask: (N,) boolean mask
                - correction_label: int
                - anchor_masks: Dict[int, tensor]
                Or None if no errors remain
        """
        # Find largest error region
        error_class, error_count = self.find_largest_error_region(
            pred, gt, num_classes
        )

        if error_count == 0:
            # No errors - perfect segmentation!
            return None

        # Get all points that should be error_class but are not
        gt_mask = (gt == error_class)
        error_mask = gt_mask & (pred != error_class)

        if error_mask.sum() == 0:
            return None

        # Select a region of error points (simulate click extent)
        error_indices = torch.where(error_mask)[0]

        if len(error_indices) > self.region_size:
            # Randomly sample region_size points
            selected_indices = np.random.choice(
                error_indices.cpu().numpy(),
                size=self.region_size,
                replace=False
            )
            selected_indices = torch.from_numpy(selected_indices).to(pred.device)
        else:
            # Use all error points
            selected_indices = error_indices

        # Create correction mask
        correction_mask = torch.zeros_like(pred, dtype=torch.bool)
        correction_mask[selected_indices] = True

        # Create anchor masks (correctly predicted regions of other classes)
        anchor_masks = {}

        for cls in range(num_classes):
            if cls == error_class:
                continue  # Skip the correction class

            # Anchor = correctly predicted points of this class
            gt_cls_mask = (gt == cls)
            pred_cls_mask = (pred == cls)
            anchor_mask = gt_cls_mask & pred_cls_mask

            if anchor_mask.sum() > 0:
                anchor_masks[cls] = anchor_mask

        click = {
            'correction_mask': correction_mask,
            'correction_label': error_class,
            'anchor_masks': anchor_masks,
            'error_count': error_count,
            'region_size': correction_mask.sum().item()
        }

        return click

    def generate_click_sequence(self, initial_pred: torch.Tensor,
                               gt: torch.Tensor,
                               num_classes: int,
                               max_clicks: int = 10) -> list:
        """
        Generate a sequence of simulated clicks.

        Args:
            initial_pred: (N,) initial predictions
            gt: (N,) ground truth labels
            num_classes: Number of classes
            max_clicks: Maximum number of clicks to generate

        Returns:
            clicks: List of click dicts
        """
        clicks = []
        current_pred = initial_pred.clone()

        for i in range(max_clicks):
            click = self.generate_click(current_pred, gt, num_classes, clicks)

            if click is None:
                # No more errors
                print(f"Perfect segmentation reached after {i} clicks!")
                break

            clicks.append(click)

            # Simulate improvement: assume correction is applied perfectly
            # (In real experiment, this will be done by RMPU)
            # For planning purposes, just mark these as corrected
            current_pred[click['correction_mask']] = click['correction_label']

        return clicks


def visualize_click(points: np.ndarray,
                   click: Dict,
                   pred: np.ndarray,
                   gt: np.ndarray,
                   save_path: Optional[str] = None):
    """
    Visualize a click region and anchor regions.

    Args:
        points: (N, 3) point coordinates
        click: Click dict from generate_click
        pred: (N,) predicted labels
        gt: (N,) ground truth labels
        save_path: Optional path to save visualization
    """
    import open3d as o3d

    # Create point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # Color by role
    colors = np.zeros((len(points), 3))

    # Background (gray)
    colors[:] = [0.5, 0.5, 0.5]

    # Correction region (yellow)
    correction_mask = click['correction_mask'].cpu().numpy()
    colors[correction_mask] = [1.0, 1.0, 0.0]

    # Anchor regions (green)
    for anchor_mask in click['anchor_masks'].values():
        anchor_mask_np = anchor_mask.cpu().numpy()
        colors[anchor_mask_np] = [0.0, 1.0, 0.0]

    pcd.colors = o3d.utility.Vector3dVector(colors)

    if save_path:
        o3d.io.write_point_cloud(save_path, pcd)
        print(f"Saved click visualization to {save_path}")
    else:
        o3d.visualization.draw_geometries([pcd],
                                         window_name="Click Region",
                                         width=800, height=600)


if __name__ == "__main__":
    # Test click simulator
    print("Testing Click Simulator...")

    # Create dummy data
    N = 1000
    num_classes = 3

    gt = torch.randint(0, num_classes, (N,))
    pred = gt.clone()

    # Introduce errors (20% error rate)
    error_mask = torch.rand(N) < 0.2
    pred[error_mask] = torch.randint(0, num_classes, (error_mask.sum(),))

    # Create simulator
    simulator = ClickSimulator(region_size=256)

    # Generate clicks
    clicks = simulator.generate_click_sequence(pred, gt, num_classes, max_clicks=10)

    print(f"Generated {len(clicks)} clicks")
    for i, click in enumerate(clicks):
        print(f"Click {i+1}: Correct {click['region_size']} points to class {click['correction_label']}")
        print(f"  Anchors: {list(click['anchor_masks'].keys())}")
