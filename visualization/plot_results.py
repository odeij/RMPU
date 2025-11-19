"""
Visualization and Plotting for RMPU Results

Generates:
1. mIoU vs Clicks curve
2. ND% vs Clicks curve
3. Latency distribution
4. Qualitative comparison panels
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List
import open3d as o3d


def plot_miou_vs_clicks(results: Dict, save_path: str = None):
    """
    Plot mIoU progression over clicks.

    Args:
        results: Results dict from experiment
        save_path: Path to save figure
    """
    miou_history = results['metrics_history']['miou']
    clicks = list(range(len(miou_history)))

    plt.figure(figsize=(10, 6))
    plt.plot(clicks, miou_history, 'b-o', linewidth=2, markersize=8)
    plt.xlabel('Number of Clicks', fontsize=14)
    plt.ylabel('mIoU', fontsize=14)
    plt.title('RMPU: mIoU vs Clicks', fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3)

    # Highlight monotonicity
    is_monotonic = results['summary']['is_monotonic']
    color = 'green' if is_monotonic else 'red'
    status = 'Monotonic ✓' if is_monotonic else 'Non-Monotonic ✗'
    plt.text(0.02, 0.98, status,
            transform=plt.gca().transAxes,
            fontsize=12, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor=color, alpha=0.3))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved mIoU plot to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_nd_percentage(results: Dict, save_path: str = None):
    """
    Plot Non-Degradation percentage over clicks.

    Args:
        results: Results dict from experiment
        save_path: Path to save figure
    """
    # Compute cumulative ND% at each click
    clicks_data = results['clicks']
    nd_values = []

    anchor_ious = []
    for click_data in clicks_data:
        # Extract anchor IoUs
        for key, value in click_data.items():
            if 'anchor' in key and 'iou_new' in key:
                anchor_ious.append(value)

        # Compute ND% so far
        if len(anchor_ious) > 0:
            nd_pct = sum(1 for iou in anchor_ious if iou >= 0.99) / len(anchor_ious) * 100
        else:
            nd_pct = 100.0

        nd_values.append(nd_pct)

    clicks = list(range(1, len(nd_values) + 1))

    plt.figure(figsize=(10, 6))
    plt.plot(clicks, nd_values, 'g-o', linewidth=2, markersize=8)
    plt.axhline(y=99.0, color='r', linestyle='--', linewidth=2, label='Target (99%)')
    plt.xlabel('Number of Clicks', fontsize=14)
    plt.ylabel('Non-Degradation % (ND%)', fontsize=14)
    plt.title('RMPU: Anchor Stability', fontsize=16, fontweight='bold')
    plt.ylim([95, 101])
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)

    final_nd = results['summary']['nd_percentage']
    status = f"Final ND%: {final_nd:.2f}%"
    color = 'green' if final_nd >= 99.0 else 'orange'
    plt.text(0.02, 0.02, status,
            transform=plt.gca().transAxes,
            fontsize=12, verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor=color, alpha=0.3))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved ND% plot to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_latency_distribution(results: Dict, save_path: str = None):
    """
    Plot latency distribution.

    Args:
        results: Results dict from experiment
        save_path: Path to save figure
    """
    latencies = results['metrics_history']['latency']

    plt.figure(figsize=(10, 6))
    plt.hist(latencies, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
    plt.axvline(x=5.0, color='r', linestyle='--', linewidth=2, label='Target (5ms)')
    plt.xlabel('Latency (ms)', fontsize=14)
    plt.ylabel('Count', fontsize=14)
    plt.title('RMPU: Update Latency Distribution', fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    plt.legend(fontsize=12)

    mean_latency = results['summary']['mean_latency_ms']
    max_latency = results['summary']['max_latency_ms']
    stats = f"Mean: {mean_latency:.2f}ms\nMax: {max_latency:.2f}ms"
    plt.text(0.98, 0.98, stats,
            transform=plt.gca().transAxes,
            fontsize=11, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved latency plot to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_all_metrics(results: Dict, output_dir: Path):
    """
    Generate all plots.

    Args:
        results: Results dict from experiment
        output_dir: Directory to save plots
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    print("\nGenerating plots...")

    plot_miou_vs_clicks(results, str(output_dir / "miou_vs_clicks.png"))
    plot_nd_percentage(results, str(output_dir / "nd_percentage.png"))
    plot_latency_distribution(results, str(output_dir / "latency_distribution.png"))

    print(f"\nAll plots saved to {output_dir}/")


def create_comparison_panel(ply_files: List[str], titles: List[str],
                           save_path: str = None):
    """
    Create a comparison panel of multiple point clouds.

    Args:
        ply_files: List of PLY file paths
        titles: List of titles for each point cloud
        save_path: Path to save the panel image
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    n = len(ply_files)
    fig = plt.figure(figsize=(6*n, 6))

    for i, (ply_file, title) in enumerate(zip(ply_files, titles)):
        # Read point cloud
        pcd = o3d.io.read_point_cloud(ply_file)
        points = np.asarray(pcd.points)
        colors = np.asarray(pcd.colors)

        # Plot
        ax = fig.add_subplot(1, n, i+1, projection='3d')
        ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                  c=colors, s=1, alpha=0.6)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.view_init(elev=20, azim=45)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"Saved comparison panel to {save_path}")
    else:
        plt.show()

    plt.close()


def create_qualitative_panels(output_dir: Path):
    """
    Create qualitative comparison panels.

    Args:
        output_dir: Output directory with PLY files
    """
    output_dir = Path(output_dir)

    # Find PLY files
    gt_file = output_dir / "ground_truth.ply"
    initial_file = output_dir / "initial_prediction.ply"

    # Find last prediction file
    pred_files = sorted(output_dir.glob("prediction_click_*.ply"))

    if not pred_files:
        print("No prediction files found for qualitative panel")
        return

    final_file = pred_files[-1]

    # Create panel
    if gt_file.exists() and initial_file.exists() and final_file.exists():
        print("\nCreating qualitative comparison panel...")
        create_comparison_panel(
            [str(gt_file), str(initial_file), str(final_file)],
            ["Ground Truth", "Initial Prediction", "After RMPU Updates"],
            save_path=str(output_dir / "qualitative_panel.png")
        )


def main():
    """Generate all visualizations."""
    import argparse

    parser = argparse.ArgumentParser(description="Visualize RMPU Results")
    parser.add_argument('--results', type=str, default='outputs/results.json',
                       help='Path to results JSON file')
    parser.add_argument('--output_dir', type=str, default='outputs',
                       help='Output directory for plots')

    args = parser.parse_args()

    # Load results
    results_path = Path(args.results)
    if not results_path.exists():
        print(f"Error: Results file not found at {results_path}")
        print("Run experiments/run_synthetic.py first!")
        return

    with open(results_path, 'r') as f:
        results = json.load(f)

    # Generate plots
    output_dir = Path(args.output_dir)
    plot_all_metrics(results, output_dir)

    # Create qualitative panels
    create_qualitative_panels(output_dir)

    print("\n" + "="*60)
    print("Visualization complete!")
    print("="*60)


if __name__ == "__main__":
    main()
