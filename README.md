# RMPU: Region-Monotone Projected Updates

A safe-by-construction interactive segmentation method that guarantees:
- **Region monotonicity**: Every user correction helps or does nothing, never harms
- **Anchor protection**: Previously correct regions remain stable

## Theoretical Framework

The model applies an update only if:
- It improves the corrected region by ≥ δ (delta)
- Does not degrade anchor regions by more than ≤ ε (epsilon)

### Safety Mechanisms

1. **CE (Cross-Entropy)**: Drives corrections
2. **KL (Kullback-Leibler)**: Regularizes anchors
3. **Shrink Step**: Backtrack and retry smaller updates when unsafe
4. **Projection Step**: Adjust probabilities directly to enforce constraints

## Project Structure

```
rmpu/
├── data/               # Synthetic and real data
├── models/             # Neural network models
├── rmpu/               # Core RMPU implementation
│   ├── safety_gate.py  # CE + KL + shrink + projection
│   ├── projection.py   # Constraint projection
│   └── metrics.py      # mIoU, ND%, latency
├── experiments/        # Experiment runners
├── visualization/      # Plotting and 3D viz
└── outputs/            # Results, plots, checkpoints
```

## Phase 1: Proof of Concept (Current)

- Synthetic 3D data (blue sphere, red cube, gray background)
- Simulated clicks on largest error region
- Verify RMPU safety gate
- Target metrics:
  - Monotonic mIoU increase
  - Anchor ND% ≥ 99%
  - Latency < 5 ms per update

## Phase 2: Real Data (Next)

- S3DIS and SemanticKITTI datasets
- Point Transformer backbone (frozen) + RMPU head
- Full evaluation: mIoU@k, AUC-Clicks, ND%, Latency

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Generate synthetic data and run experiment
python experiments/run_synthetic.py

# Visualize results
python visualization/plot_results.py
```
