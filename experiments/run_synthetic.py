"""
Main Experiment Runner for Synthetic Data

Runs the full RMPU pipeline:
1. Generate synthetic data
2. Initialize model with random weights
3. Simulate clicks on error regions
4. Apply RMPU safety gate for each click
5. Track metrics (mIoU, ND%, latency)
6. Save results
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
import yaml
import json
from pathlib import Path

from data.synthetic_data import SyntheticDataGenerator, get_label_colors
from models.simple_segmenter import SimplePointSegmenter, initialize_model
from rmpu import RMPUSafetyGate, ClickSimulator, MetricsTracker


class RMPUExperiment:
    """RMPU Proof-of-Concept Experiment."""

    def __init__(self, config_path: str = "config.yaml"):
        """Initialize experiment with config."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")

        # Create output directory
        self.output_dir = Path("outputs")
        self.output_dir.mkdir(exist_ok=True)

        # Initialize components
        self.data_generator = SyntheticDataGenerator(self.config['data'])
        self.model = initialize_model(self.config['model'], self.device)
        self.safety_gate = RMPUSafetyGate(**self.config['rmpu'])
        self.click_simulator = ClickSimulator(
            self.config['simulation']['click_region_size']
        )
        self.metrics_tracker = MetricsTracker(
            self.config['model']['num_classes']
        )

        # Data
        self.points = None
        self.gt_labels = None
        self.colors_gt = None

    def generate_data(self):
        """Generate synthetic point cloud data."""
        print("Generating synthetic data...")
        points, gt_labels, colors = self.data_generator.generate()

        # Save to file
        self.data_generator.save_ply(
            points, colors,
            str(self.output_dir / "ground_truth.ply")
        )

        # Convert to torch
        self.points = torch.from_numpy(points).float().to(self.device)
        self.gt_labels = torch.from_numpy(gt_labels).long().to(self.device)
        self.colors_gt = colors

        print(f"Generated {len(points)} points")
        print(f"Class distribution: {np.bincount(gt_labels)}")

    def get_initial_predictions(self) -> torch.Tensor:
        """Get initial predictions from randomly initialized model."""
        with torch.no_grad():
            pred = self.model.predict(self.points)
        return pred

    def run_experiment(self, num_clicks: int = None):
        """
        Run the full experiment.

        Args:
            num_clicks: Number of clicks to simulate (if None, use config)
        """
        if num_clicks is None:
            num_clicks = self.config['simulation']['num_clicks']

        print(f"\n{'='*60}")
        print(f"Starting RMPU Experiment with {num_clicks} clicks")
        print(f"{'='*60}\n")

        # Generate data
        self.generate_data()

        # Get initial predictions
        print("Getting initial predictions...")
        pred = self.get_initial_predictions()

        # Compute initial mIoU
        initial_miou = self.metrics_tracker.compute_miou(
            pred, self.gt_labels, self.config['model']['num_classes']
        )
        print(f"Initial mIoU: {initial_miou:.4f}")

        # Save initial predictions
        self.save_prediction(pred, "initial_prediction.ply")

        # Results storage
        results = {
            'config': self.config,
            'initial_miou': initial_miou,
            'clicks': [],
            'metrics_history': []
        }

        # Simulate clicks
        for click_idx in range(num_clicks):
            print(f"\n{'-'*60}")
            print(f"Click {click_idx + 1}/{num_clicks}")
            print(f"-"*60)

            # Generate click
            click = self.click_simulator.generate_click(
                pred, self.gt_labels,
                self.config['model']['num_classes']
            )

            if click is None:
                print("✓ Perfect segmentation reached!")
                break

            print(f"Correction: {click['region_size']} points → class {click['correction_label']}")
            print(f"Anchors: {list(click['anchor_masks'].keys())}")

            # Apply RMPU update
            result = self.safety_gate.apply_update(
                self.model,
                self.points,
                click['correction_mask'],
                click['correction_label'],
                click['anchor_masks'],
                self.gt_labels
            )

            # Get updated predictions
            with torch.no_grad():
                pred = self.model.predict(self.points)

            # Update metrics
            self.metrics_tracker.update(pred, self.gt_labels, result)

            # Print result
            status = "✓ COMMITTED" if result['committed'] else "✗ REJECTED"
            print(f"\nResult: {status}")
            print(f"Latency: {result['latency_ms']:.2f} ms")
            print(f"Improvement: {result['metrics'].get('improvement', 0):.4f}")
            print(f"Max Degradation: {result['metrics'].get('max_degradation', 0):.4f}")

            current_miou = self.metrics_tracker.miou_history[-1]
            print(f"Current mIoU: {current_miou:.4f}")

            # Save click results
            click_result = {
                'click_idx': click_idx,
                'correction_label': click['correction_label'],
                'region_size': click['region_size'],
                'committed': result['committed'],
                'latency_ms': result['latency_ms'],
                'miou': current_miou,
                **result['metrics']
            }
            results['clicks'].append(click_result)

            # Save prediction after this click
            if click_idx % 2 == 0 or click_idx == num_clicks - 1:
                self.save_prediction(
                    pred,
                    f"prediction_click_{click_idx+1:02d}.ply"
                )

        # Final summary
        print(f"\n{'='*60}")
        print("Experiment Complete!")
        print(f"{'='*60}")

        self.metrics_tracker.print_summary()

        # Save results
        summary = self.metrics_tracker.get_summary()
        results['summary'] = summary
        results['metrics_history'] = {
            'miou': self.metrics_tracker.miou_history,
            'latency': self.metrics_tracker.latency_history,
            'committed': self.metrics_tracker.committed_history,
            'improvement': self.metrics_tracker.improvement_history,
            'degradation': self.metrics_tracker.degradation_history,
        }

        results_path = self.output_dir / "results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\nResults saved to {results_path}")

        return results

    def save_prediction(self, pred: torch.Tensor, filename: str):
        """Save prediction as PLY file."""
        import open3d as o3d

        pred_np = pred.cpu().numpy()
        colors = get_label_colors(pred_np)

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.points.cpu().numpy())
        pcd.colors = o3d.utility.Vector3dVector(colors)

        save_path = self.output_dir / filename
        o3d.io.write_point_cloud(str(save_path), pcd)
        print(f"Saved prediction to {save_path}")


def main():
    """Run experiment."""
    import argparse

    parser = argparse.ArgumentParser(description="Run RMPU Synthetic Experiment")
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to config file')
    parser.add_argument('--num_clicks', type=int, default=None,
                       help='Number of clicks to simulate')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')

    args = parser.parse_args()

    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Run experiment
    experiment = RMPUExperiment(args.config)
    results = experiment.run_experiment(args.num_clicks)

    # Print key metrics
    print("\n" + "="*60)
    print("Key Metrics:")
    print("="*60)
    summary = results['summary']
    print(f"✓ Monotonic mIoU: {summary['is_monotonic']}")
    print(f"✓ Final mIoU: {summary['final_miou']:.4f}")
    print(f"✓ ND%: {summary['nd_percentage']:.2f}% (target: ≥99%)")
    print(f"✓ Mean Latency: {summary['mean_latency_ms']:.2f} ms (target: <5ms)")
    print("="*60)


if __name__ == "__main__":
    main()
