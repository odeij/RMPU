# RMPU Quick Start Guide

## Installation

1. **Install dependencies:**
```bash
cd /home/ojamaled/rmpu
pip install -r requirements.txt
```

## Running Phase 1 Proof-of-Concept

### Step 1: Run Synthetic Experiment

```bash
python experiments/run_synthetic.py --num_clicks 10 --seed 42
```

This will:
- Generate synthetic 3D data (sphere + cube + background)
- Initialize a model with random weights
- Simulate 10 user clicks on error regions
- Apply RMPU safety gate for each update
- Save results to `outputs/results.json`
- Save point clouds to `outputs/*.ply`

**Expected output:**
- Terminal will show progress for each click
- Metrics: mIoU improvement, ND%, latency
- Files in `outputs/`:
  - `ground_truth.ply` - original labeled data
  - `initial_prediction.ply` - before corrections
  - `prediction_click_*.ply` - after each click
  - `results.json` - full metrics

### Step 2: Generate Visualizations

```bash
python visualization/plot_results.py
```

This will generate:
- `outputs/miou_vs_clicks.png` - Performance curve
- `outputs/nd_percentage.png` - Safety curve (anchor stability)
- `outputs/latency_distribution.png` - Timing analysis
- `outputs/qualitative_panel.png` - Visual comparison

### Step 3: View Point Clouds

You can view the `.ply` files using:

**Open3D (Python):**
```python
import open3d as o3d
pcd = o3d.io.read_point_cloud("outputs/ground_truth.ply")
o3d.visualization.draw_geometries([pcd])
```

**MeshLab (GUI):**
```bash
meshlab outputs/ground_truth.ply
```

**CloudCompare:**
```bash
cloudcompare outputs/ground_truth.ply
```

## Configuration

Edit `config.yaml` to customize:

```yaml
# Data parameters
data:
  n_points: 2048        # Number of points
  sphere_radius: 1.5    # Size of sphere
  cube_size: 2.0        # Size of cube

# RMPU safety parameters
rmpu:
  delta: 0.01          # Min improvement (1%)
  epsilon: 0.001       # Max degradation (0.1%)
  max_shrink_steps: 5  # Backtracking attempts
  shrink_factor: 0.5   # Step reduction

# Simulation
simulation:
  num_clicks: 10       # Number of corrections
  click_region_size: 256  # Points per click
```

## Expected Results (Phase 1 Targets)

✓ **Monotonic mIoU**: Should increase or stay constant
✓ **ND% ≥ 99%**: Anchor regions remain stable
✓ **Latency < 5ms**: Fast updates

## Troubleshooting

### ModuleNotFoundError
Make sure you're in the project directory:
```bash
cd /home/ojamaled/rmpu
python experiments/run_synthetic.py
```

### CUDA/GPU Issues
The code works on CPU by default. To force CPU:
```python
# In the experiment file, it auto-detects:
self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
```

### Open3D Visualization
If visualization doesn't work (headless server), skip it:
- The PLY files are still saved
- Use plots instead: `python visualization/plot_results.py`

## Next Steps (Phase 2)

Once Phase 1 results look good:

1. **Integrate real datasets:**
   - S3DIS (indoor scenes)
   - SemanticKITTI (outdoor lidar)

2. **Use Point Transformer backbone:**
   - Replace `SimplePointSegmenter` with pre-trained Point Transformer
   - Freeze backbone, train only RMPU head

3. **Scale experiments:**
   - 100+ clicks per scene
   - Multiple scenes
   - Compare with baselines (no safety gate)

4. **Full evaluation:**
   - mIoU@k (k=1,5,10 clicks)
   - AUC-Clicks
   - User study (optional)

## File Structure

```
rmpu/
├── config.yaml              # Configuration
├── requirements.txt         # Dependencies
├── README.md               # Project overview
├── QUICKSTART.md          # This guide
│
├── data/
│   └── synthetic_data.py   # Data generation
│
├── models/
│   └── simple_segmenter.py # MLP model
│
├── rmpu/                   # Core RMPU implementation
│   ├── safety_gate.py     # Main algorithm
│   ├── projection.py      # Constraint projection
│   ├── metrics.py         # Evaluation metrics
│   └── click_simulator.py # Simulated clicks
│
├── experiments/
│   └── run_synthetic.py   # Main experiment
│
├── visualization/
│   └── plot_results.py    # Generate plots
│
└── outputs/               # Results (auto-generated)
    ├── results.json
    ├── *.ply
    └── *.png
```
