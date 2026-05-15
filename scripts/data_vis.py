"""
Visualize feature matrices from X_train/X_test .npy files and save image plots.

Usage:
  python scripts/data_vis.py
  python scripts/data_vis.py --num-samples 6 --cmap viridis
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
VIZ_DIR = PROJECT_ROOT / "visualizations"


def to_2d_matrix(sample: np.ndarray) -> np.ndarray:
    """Convert one sample into a 2D matrix suitable for imshow."""
    if sample.ndim == 2:
        return sample
    if sample.ndim == 1:
        # Fall back to a row image if no 2D structure is available.
        return sample.reshape(1, -1)
    # For 3D+ samples, collapse all but the last axis.
    return sample.reshape(-1, sample.shape[-1])


def save_sample_grid(x: np.ndarray, split_name: str, out_dir: Path, num_samples: int, cmap: str) -> None:
    """Save a grid of sample feature images for a split."""
    if len(x) == 0:
        print(f"Skipping {split_name}: empty array")
        return

    n = min(num_samples, len(x))
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False)
    fig.suptitle(f"{split_name} feature images (first {n} samples)", fontsize=13, fontweight="bold")

    for i in range(nrows * ncols):
        ax = axes[i // ncols][i % ncols]
        if i < n:
            mat = to_2d_matrix(x[i])
            im = ax.imshow(mat, aspect="auto", cmap=cmap)
            ax.set_title(f"{split_name} sample {i}")
            ax.set_xlabel("Feature Index")
            ax.set_ylabel("Cycle / Row")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            ax.axis("off")

    fig.tight_layout()
    out_path = out_dir / f"{split_name.lower()}_sample_feature_images.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def save_mean_image(x: np.ndarray, split_name: str, out_dir: Path, cmap: str) -> None:
    """Save mean feature image over all samples for a split."""
    if len(x) == 0:
        return

    mats = np.stack([to_2d_matrix(s) for s in x], axis=0)
    mean_mat = mats.mean(axis=0)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    im = ax.imshow(mean_mat, aspect="auto", cmap=cmap)
    ax.set_title(f"{split_name} mean feature image", fontweight="bold")
    ax.set_xlabel("Feature Index")
    ax.set_ylabel("Cycle / Row")
    fig.colorbar(im, ax=ax)

    fig.tight_layout()
    out_path = out_dir / f"{split_name.lower()}_mean_feature_image.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize X_train/X_test features from .npy files")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Directory containing X_train.npy and X_test.npy")
    parser.add_argument("--out-dir", type=Path, default=VIZ_DIR, help="Directory to save visualization images")
    parser.add_argument("--num-samples", type=int, default=4, help="Number of samples to plot per split")
    parser.add_argument("--cmap", type=str, default="magma", help="Matplotlib colormap for images")
    args = parser.parse_args()

    x_train_path = args.data_dir / "X_train.npy"
    x_test_path = args.data_dir / "X_test.npy"

    if not x_train_path.exists() or not x_test_path.exists():
        raise FileNotFoundError(
            f"Missing input file(s). Expected: {x_train_path} and {x_test_path}"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)

    x_train = np.load(x_train_path)
    x_test = np.load(x_test_path)

    print(f"Loaded X_train: shape={x_train.shape}, dtype={x_train.dtype}")
    print(f"Loaded X_test : shape={x_test.shape}, dtype={x_test.dtype}")

    save_sample_grid(x_train, "X_train", args.out_dir, args.num_samples, args.cmap)
    save_sample_grid(x_test, "X_test", args.out_dir, args.num_samples, args.cmap)

    save_mean_image(x_train, "X_train", args.out_dir, args.cmap)
    save_mean_image(x_test, "X_test", args.out_dir, args.cmap)

    print(f"Done. Visualizations saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
