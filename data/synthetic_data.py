"""
Synthetic 3D Point Cloud Data Generation

Generates a cube of space with:
- Class 0: Gray background
- Class 1: Blue sphere
- Class 2: Red cube
"""

import numpy as np
import open3d as o3d
from typing import Tuple, Dict


class SyntheticDataGenerator:
    """Generate synthetic 3D segmentation data."""

    def __init__(self, config: Dict):
        self.n_points = config['n_points']
        self.space_size = config['space_size']
        self.sphere_center = np.array(config['sphere_center'])
        self.sphere_radius = config['sphere_radius']
        self.cube_center = np.array(config['cube_center'])
        self.cube_size = config['cube_size']
        self.noise_std = config['noise_std']

    def generate(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate synthetic point cloud with ground truth labels.

        Returns:
            points: (N, 3) array of xyz coordinates
            labels: (N,) array of ground truth labels {0, 1, 2}
            colors: (N, 3) array of RGB colors for visualization
        """
        # Generate random points in space
        points = np.random.uniform(0, self.space_size, (self.n_points, 3))

        # Add slight noise
        points += np.random.normal(0, self.noise_std, points.shape)

        # Initialize labels as background (0)
        labels = np.zeros(self.n_points, dtype=np.int64)

        # Assign sphere points (Class 1)
        dist_to_sphere = np.linalg.norm(points - self.sphere_center, axis=1)
        sphere_mask = dist_to_sphere <= self.sphere_radius
        labels[sphere_mask] = 1

        # Assign cube points (Class 2)
        cube_min = self.cube_center - self.cube_size / 2
        cube_max = self.cube_center + self.cube_size / 2
        cube_mask = np.all((points >= cube_min) & (points <= cube_max), axis=1)
        labels[cube_mask] = 2

        # Create colors: gray (background), blue (sphere), red (cube)
        colors = np.zeros((self.n_points, 3))
        colors[labels == 0] = [0.5, 0.5, 0.5]  # Gray
        colors[labels == 1] = [0.0, 0.0, 1.0]  # Blue
        colors[labels == 2] = [1.0, 0.0, 0.0]  # Red

        return points, labels, colors

    def visualize(self, points: np.ndarray, colors: np.ndarray,
                  window_name: str = "Synthetic Data"):
        """Visualize point cloud using Open3D."""
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)

        o3d.visualization.draw_geometries([pcd],
                                          window_name=window_name,
                                          width=800,
                                          height=600)

    def save_ply(self, points: np.ndarray, colors: np.ndarray,
                 filepath: str):
        """Save point cloud to PLY file."""
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        o3d.io.write_point_cloud(filepath, pcd)
        print(f"Saved point cloud to {filepath}")


def get_label_colors(labels: np.ndarray) -> np.ndarray:
    """Convert labels to colors for visualization."""
    colors = np.zeros((len(labels), 3))
    colors[labels == 0] = [0.5, 0.5, 0.5]  # Gray
    colors[labels == 1] = [0.0, 0.0, 1.0]  # Blue
    colors[labels == 2] = [1.0, 0.0, 0.0]  # Red
    return colors


if __name__ == "__main__":
    # Test data generation
    import yaml

    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    generator = SyntheticDataGenerator(config['data'])
    points, labels, colors = generator.generate()

    print(f"Generated {len(points)} points")
    print(f"Class distribution: {np.bincount(labels)}")

    # Visualize
    generator.visualize(points, colors)
