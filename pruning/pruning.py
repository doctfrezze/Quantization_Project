#!/usr/bin/env python3
"""
Model Pruning and Performance Evaluation Script

Applies structured pruning to the SimpleMATR1CNN model and evaluates performance.
Tests impact on model size, inference speed, and accuracy.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn.utils import prune
import numpy as np
import json
import time
import gzip
import pickle
import tarfile
import io

# Add parent directory to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.export_cnn import SimpleMATR1CNN


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error."""
    eps = 1e-8
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps))) * 100.0)


def get_file_size(model_path: Path) -> float:
    """Get the file size of a saved model in MB."""
    if not model_path.exists():
        return None
    return model_path.stat().st_size / 1024 / 1024


def count_parameters(model: nn.Module, include_pruned: bool = True) -> dict:
    """
    Count total and active parameters in the model.
    
    Args:
        model: PyTorch model
        include_pruned: If True, counts pruned parameters; if False, only counts non-pruned
        
    Returns:
        Dictionary with parameter counts
    """
    total_params = 0
    active_params = 0
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            total_params += param.numel()
            
            # Check if this parameter is pruned
            if 'weight' in name and hasattr(model.state_dict()[name], 'shape'):
                # For pruned weights, count non-zero elements
                param_data = param.data if hasattr(param, 'data') else param
                active_params += (param_data != 0).sum().item()
            else:
                active_params += param.numel()
    
    return {
        'total': total_params,
        'active': active_params,
        'pruned': total_params - active_params,
        'sparsity': (total_params - active_params) / total_params if total_params > 0 else 0
    }


def apply_pruning(model: nn.Module, pruning_amount: float = 0.3, norm_type: float = float('-inf')) -> nn.Module:
    """
    Apply structured pruning to the model using L-n norm.
    
    Prunes channels/neurons with the lowest L-n norm along the specified dimension.
    Uses torch.nn.utils.prune.ln_structured as per:
    https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.prune.ln_structured.html
    
    Args:
        model: Model to prune
        pruning_amount: Fraction of channels to prune (0.0 to 1.0) or absolute count (int).
                       Per PyTorch docs: if float, should be between 0.0 and 1.0.
        norm_type: Type of L-n norm to use for importance scoring.
                  Valid values per torch.norm() docs: int, float, inf, -inf, 'fro', 'nuc'.
                  Default: float('-inf') for L-infinity norm (max absolute value).
        
    Returns:
        Pruned model with pruning masks applied
    """
    print(f"Applying {pruning_amount*100:.0f}% structured pruning using L-{norm_type} norm...")
    
    # Store modules to prune for later
    modules_to_prune = []
    
    # Apply structured pruning to Conv2d layers (prune entire channels)
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            # For Conv2d: weight shape is (out_channels, in_channels, H, W)
            # Prune along dim=0 to remove entire output channels with lowest L-n norm
            # Per torch.nn.utils.prune.ln_structured documentation:
            # https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.prune.ln_structured.html
            prune.ln_structured(
                module=module,
                name='weight',
                amount=pruning_amount,
                n=norm_type,          # L-n norm type for importance scoring
                dim=0,                 # Dimension 0 = output channels for Conv2d
                importance_scores=None # Use weight values as importance by default
            )
            modules_to_prune.append((module, 'weight'))
            print(f"  ✓ Pruned {name}")
        
        elif isinstance(module, nn.Linear):
            # For Linear layers: weight shape is (out_features, in_features)
            # Prune along dim=0 to remove entire output neurons with lowest L-n norm
            # Per torch.nn.utils.prune.ln_structured documentation
            prune.ln_structured(
                module=module,
                name='weight',
                amount=pruning_amount,
                n=norm_type,          # L-n norm type for importance scoring
                dim=0,                 # Dimension 0 = output neurons for Linear
                importance_scores=None # Use weight values as importance by default
            )
            modules_to_prune.append((module, 'weight'))
            print(f"  ✓ Pruned {name}")
    
    # Make pruning permanent by removing masks and zeroing out weights
    for module, name in modules_to_prune:
        prune.remove(module, name)
    
    print("✓ Pruning permanent (masks removed, zeros kept)")
    return model


def test_inference(model: nn.Module, x_test: np.ndarray, device: str = 'cpu', num_runs: int = 10) -> tuple:
    """
    Test inference speed and return predictions in z-normalized space.
    
    Args:
        model: PyTorch model
        x_test: Test input data
        device: Device to run on
        num_runs: Number of inference runs for averaging
        
    Returns:
        Tuple of (average_time_ms, predictions_z_score)
    """
    model.eval()
    model.to(device)
    
    x_test_tensor = torch.from_numpy(x_test).float().to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(3):
            _ = model(x_test_tensor)
    
    # Benchmark
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.time()
            predictions = model(x_test_tensor)
            times.append((time.time() - start) * 1000)  # Convert to ms
    
    avg_time = np.mean(times)
    predictions_np = predictions.cpu().numpy()
    
    return avg_time, predictions_np


def inverse_transform_labels(y_pred_z: np.ndarray, mean_log: float, std_log: float) -> np.ndarray:
    """Inverse transform z-normalized predictions to raw RUL values."""
    y_pred_log = y_pred_z * std_log + mean_log
    y_pred_raw = np.exp(y_pred_log)
    return y_pred_raw


def save_pruned_model(model: nn.Module, save_path: Path) -> None:
    """Save the pruned model state dict."""
    torch.save(model.state_dict(), save_path)
    print(f"✓ Pruned model saved to: {save_path}")


def save_pruned_model_compressed(model: nn.Module, save_path: Path) -> None:
    """
    Save the pruned model with gzip compression for file size reduction.
    
    This significantly reduces file size by compressing the sparse tensors.
    
    Args:
        model: Model to save
        save_path: Path to save to (will add .gz extension)
    """
    import io
    
    # Create compressed file path
    if not str(save_path).endswith('.gz'):
        save_path = Path(str(save_path) + '.gz')
    
    # Save to bytes then compress
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    
    # Compress with gzip
    with gzip.open(save_path, 'wb') as f:
        f.write(buffer.read())
    
    print(f"✓ Pruned model (compressed) saved to: {save_path}")


def save_pruned_model_pkl(model: nn.Module, save_path: Path, label_transform: dict, metadata: dict = None) -> None:
    """
    Save the pruned model in pickle format as a portable package.
    
    Creates a dictionary package containing the model state dict and metadata,
    avoiding serialization of class definitions (which causes ModuleNotFoundError on load).
    
    Args:
        model: Model to save
        save_path: Path to save to (.pkl file)
        label_transform: Dictionary with label transform info (mean_log, std_log, etc.)
        metadata: Optional metadata dictionary
    """
    # Ensure .pkl extension
    if not str(save_path).endswith('.pkl'):
        save_path = Path(str(save_path) + '.pkl')
    
    # Create portable package (no class references stored)
    package = {
        "model_name": "SimpleMATR1CNN",
        "input_shape": [100, 1000],
        "num_features": 100 * 1000,
        "state_dict": model.state_dict(),  # Only save state dict, not the model class
        "label_transform": label_transform,
        "training": {
            "model_class": "SimpleMATR1CNN",
        },
    }
    
    # Add optional metadata
    if metadata:
        package.update(metadata)
    
    # Save package using pickle
    with open(save_path, 'wb') as f:
        pickle.dump(package, f)
    
    print(f"✓ Pruned model (pickle) saved to: {save_path}")


def save_pruned_model_tar(model: nn.Module, save_path: Path, label_transform: dict, metadata: dict = None) -> None:
    """
    Save the pruned model in TAR format (optionally compressed) as a portable package.
    
    Creates a TAR archive containing:
    - model_state_dict.pt: PyTorch state dictionary
    - metadata.json: Model metadata and label transform
    - config.json: Architecture and training configuration
    
    Args:
        model: Model to save
        save_path: Path to save to (.tar, .tar.gz, or .tar.bz2 file)
        label_transform: Dictionary with label transform info (mean_log, std_log, etc.)
        metadata: Optional metadata dictionary
    """
    # Determine tar format from extension
    save_path = Path(save_path)
    path_str = str(save_path)
    
    # Determine compression mode
    if path_str.endswith('.tar.gz'):
        tar_mode = 'w:gz'
    elif path_str.endswith('.tar.bz2'):
        tar_mode = 'w:bz2'
    elif path_str.endswith('.tar'):
        tar_mode = 'w'
    else:
        # Default to .tar.gz
        save_path = Path(path_str + '.tar.gz')
        tar_mode = 'w:gz'
    
    # Create state dict bytes
    state_dict_buffer = io.BytesIO()
    torch.save(model.state_dict(), state_dict_buffer)
    state_dict_buffer.seek(0)
    
    # Create metadata JSON
    full_metadata = {
        "model_name": "SimpleMATR1CNN",
        "input_shape": [100, 1000],
        "num_features": 100 * 1000,
        "label_transform": label_transform,
        "architecture": {
            "in_channels": 1,
            "channels": 16,
            "input_height": 100,
            "input_width": 1000,
            "kernel_size": 3,
        },
    }
    if metadata:
        full_metadata.update(metadata)
    
    metadata_json = json.dumps(full_metadata, indent=2).encode('utf-8')
    
    # Create config JSON with training info
    config = {
        "model_class": "SimpleMATR1CNN",
        "pruning_type": "structured",
        "save_format": "tar",
    }
    config_json = json.dumps(config, indent=2).encode('utf-8')
    
    # Create TAR archive
    with tarfile.open(save_path, tar_mode) as tar:
        # Add state dict
        state_dict_info = tarfile.TarInfo(name='model_state_dict.pt')
        state_dict_info.size = len(state_dict_buffer.getvalue())
        state_dict_buffer.seek(0)
        tar.addfile(state_dict_info, state_dict_buffer)
        
        # Add metadata JSON
        metadata_info = tarfile.TarInfo(name='metadata.json')
        metadata_info.size = len(metadata_json)
        tar.addfile(metadata_info, io.BytesIO(metadata_json))
        
        # Add config JSON
        config_info = tarfile.TarInfo(name='config.json')
        config_info.size = len(config_json)
        tar.addfile(config_info, io.BytesIO(config_json))
    
    print(f"✓ Pruned model (tar) saved to: {save_path}")


def main():
    print("=" * 80)
    print("MODEL PRUNING AND PERFORMANCE EVALUATION")
    print("=" * 80)
    
    model_dir = PROJECT_ROOT / "model"
    data_dir = PROJECT_ROOT / "data"
    pruning_dir = PROJECT_ROOT / "pruning"
    
    # Pruning configuration
    PRUNING_AMOUNT = 0.9  # Prune 50% of channels
    NORM_TYPE = 2.0  # Use L2 norm (standard for structured pruning)
                     # Valid values for 1D dim: 1, 2, float('inf'), float('-inf')
                     # Note: 'fro' and 'nuc' require 2D dimensions (not compatible here)
    
    # ============================================================================
    # Load test data and label transform
    # ============================================================================
    print("\n[1/6] Loading test data and label transform...")
    try:
        x_test = np.load(data_dir / "X_test.npy").astype(np.float32)
        y_test = np.load(data_dir / "y_test.npy").astype(np.float32)
        
        with open(data_dir / "label_transform.json") as f:
            label_transform = json.load(f)
        mean_log = float(label_transform["mean_log"])
        std_log = float(label_transform["std_log"])
        
        print(f"✓ Test data loaded: {x_test.shape[0]} samples")
        print(f"  Label transform: mean_log={mean_log:.6f}, std_log={std_log:.6f}")
    except Exception as e:
        print(f"❌ Error loading test data: {e}")
        return
    
    # Check device
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"  Using device: {device}")
    
    # ============================================================================
    # Load Original Model
    # ============================================================================
    print("\n[2/6] Loading ORIGINAL model...")
    try:
        original_model = SimpleMATR1CNN(in_channels=1, channels=16, input_height=100, input_width=1000)
        state_dict_path = model_dir / "matr1_cnn_state_dict.pt"
        original_model.load_state_dict(torch.load(state_dict_path, map_location='cpu'))
        original_model.eval()
        
        original_size = get_file_size(state_dict_path)
        original_params = count_parameters(original_model)
        
        print(f"✓ Original model loaded")
        print(f"  - File size: {original_size:.2f} MB")
        print(f"  - Total parameters: {original_params['total']:,}")
        
        # Test original inference
        original_time, original_pred_z = test_inference(original_model, x_test, device=device)
        original_pred_raw = inverse_transform_labels(original_pred_z, mean_log, std_log)
        
        original_rmse = rmse(y_test, original_pred_raw)
        original_mae = mae(y_test, original_pred_raw)
        original_mape = mape(y_test, original_pred_raw)
        
        print(f"  - Inference time: {original_time:.2f} ms")
        print(f"  - RMSE: {original_rmse:.4f} cycles")
        print(f"  - MAE: {original_mae:.4f} cycles")
        print(f"  - MAPE: {original_mape:.2f}%")
        
    except Exception as e:
        print(f"❌ Error loading original model: {e}")
        return
    
    # ============================================================================
    # Apply Pruning
    # ============================================================================
    print(f"\n[3/6] Applying {PRUNING_AMOUNT*100:.0f}% structured pruning...")
    try:
        pruned_model = SimpleMATR1CNN(in_channels=1, channels=16, input_height=100, input_width=1000)
        pruned_model.load_state_dict(torch.load(state_dict_path, map_location='cpu'))
        pruned_model.eval()
        
        # Apply pruning with specified norm type
        pruned_model = apply_pruning(pruned_model, pruning_amount=PRUNING_AMOUNT, norm_type=NORM_TYPE)
        
        # Count parameters
        pruned_params = count_parameters(pruned_model)
        print(f"  - Total parameters: {pruned_params['total']:,}")
        print(f"  - Active parameters: {pruned_params['active']:,}")
        print(f"  - Pruned parameters: {pruned_params['pruned']:,}")
        print(f"  - Sparsity: {pruned_params['sparsity']*100:.1f}%")
        
    except Exception as e:
        print(f"❌ Error applying pruning: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # ============================================================================
    # Save and Measure Pruned Model
    # ============================================================================
    print("\n[4/6] Saving pruned model...")
    try:
        pruned_state_path = pruning_dir / "matr1_cnn_pruned.pt"
        save_pruned_model(pruned_model, pruned_state_path)
        pruned_size = get_file_size(pruned_state_path)
        print(f"  - File size (uncompressed): {pruned_size:.2f} MB")
        
        # Also save compressed version
        pruned_compressed_path = pruning_dir / "matr1_cnn_pruned_compressed.pt.gz"
        save_pruned_model_compressed(pruned_model, pruning_dir / "matr1_cnn_pruned_compressed.pt")
        pruned_compressed_size = get_file_size(pruned_compressed_path)
        print(f"  - File size (gzip compressed): {pruned_compressed_size:.2f} MB")
        if pruned_size > 0:
            compression_ratio = pruned_size / pruned_compressed_size
            print(f"  - Compression ratio: {compression_ratio:.2f}×")
        
        # Also save as pickle
        pruned_pkl_path = pruning_dir / "matr1_cnn_pruned.pkl"
        pkl_label_transform = {
            "pipeline": ["log", "zscore"],
            "mean_log": mean_log,
            "std_log": std_log,
            "epsilon": 1e-8,
        }
        save_pruned_model_pkl(
            pruned_model,
            pruned_pkl_path,
            label_transform=pkl_label_transform,
        )
        pruned_pkl_size = get_file_size(pruned_pkl_path)
        print(f"  - File size (pickle): {pruned_pkl_size:.2f} MB")
        
    except Exception as e:
        print(f"❌ Error saving pruned model: {e}")
        return
    
    # ============================================================================
    # Test Pruned Model
    # ============================================================================
    print("\n[5/6] Testing PRUNED model...")
    try:
        # Test inference
        pruned_time, pruned_pred_z = test_inference(pruned_model, x_test, device=device)
        pruned_pred_raw = inverse_transform_labels(pruned_pred_z, mean_log, std_log)
        
        pruned_rmse = rmse(y_test, pruned_pred_raw)
        pruned_mae = mae(y_test, pruned_pred_raw)
        pruned_mape = mape(y_test, pruned_pred_raw)
        
        print(f"✓ Pruned model tested")
        print(f"  - Inference time: {pruned_time:.2f} ms")
        print(f"  - RMSE: {pruned_rmse:.4f} cycles")
        print(f"  - MAE: {pruned_mae:.4f} cycles")
        print(f"  - MAPE: {pruned_mape:.2f}%")
        
    except Exception as e:
        print(f"❌ Error testing pruned model: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # ============================================================================
    # Comparison Report
    # ============================================================================
    print("\n[6/6] PERFORMANCE COMPARISON")
    print("=" * 80)
    
    print("\n📊 MODEL SIZE COMPARISON:")
    print(f"  Original:                 {original_size:.2f} MB")
    print(f"  Pruned (uncompressed):    {pruned_size:.2f} MB")
    print(f"  Pruned (gzip compressed): {pruned_compressed_size:.2f} MB")
    print(f"  Pruned (pickle):          {pruned_pkl_size:.2f} MB")
    size_reduction_uncompressed = 100 * (1 - pruned_size / original_size)
    size_reduction_compressed = 100 * (1 - pruned_compressed_size / original_size)
    size_reduction_pkl = 100 * (1 - pruned_pkl_size / original_size)
    print(f"  → Size reduction (uncompressed): {size_reduction_uncompressed:.1f}%")
    print(f"  → Size reduction (compressed):   {size_reduction_compressed:.1f}%")
    print(f"  → Size reduction (pickle):       {size_reduction_pkl:.1f}%")
    
    print("\n📈 PARAMETER COUNT:")
    print(f"  Original:           {original_params['total']:,}")
    print(f"  Pruned (active):    {pruned_params['active']:,}")
    print(f"  Pruned (removed):   {pruned_params['pruned']:,}")
    print(f"  → Parameter reduction: {100*(1 - pruned_params['active']/original_params['total']):.1f}%")
    
    print("\n⚡ INFERENCE SPEED:")
    print(f"  Original: {original_time:.2f} ms per sample")
    print(f"  Pruned:   {pruned_time:.2f} ms per sample")
    speedup = original_time / pruned_time
    print(f"  → Speedup: {speedup:.2f}×")
    
    print("\n🎯 ACCURACY (Raw RUL cycles):")
    print(f"\n  RMSE:")
    print(f"    Original: {original_rmse:.4f}")
    print(f"    Pruned:   {pruned_rmse:.4f}")
    rmse_diff = ((pruned_rmse - original_rmse) / original_rmse) * 100
    print(f"    → Change: {rmse_diff:+.2f}%")
    
    print(f"\n  MAE:")
    print(f"    Original: {original_mae:.4f}")
    print(f"    Pruned:   {pruned_mae:.4f}")
    mae_diff = ((pruned_mae - original_mae) / original_mae) * 100
    print(f"    → Change: {mae_diff:+.2f}%")
    
    print(f"\n  MAPE:")
    print(f"    Original: {original_mape:.2f}%")
    print(f"    Pruned:   {pruned_mape:.2f}%")
    mape_diff = pruned_mape - original_mape
    print(f"    → Change: {mape_diff:+.2f}%")
    
    # ============================================================================
    # Verdict
    # ============================================================================
    print("\n" + "=" * 80)
    print("✅ VERDICT:")
    
    if size_reduction_compressed > 20:
        print(f"  ✓ Good size reduction with compression ({size_reduction_compressed:.1f}%)")
    if speedup > 1.05:
        print(f"  ✓ Faster inference ({speedup:.2f}×)")
    if abs(rmse_diff) < 5:
        print(f"  ✓ Excellent accuracy preservation ({rmse_diff:+.2f}% RMSE change)")
    
    if abs(rmse_diff) < 2 and size_reduction_compressed > 20:
        print(f"\n  🎉 Pruning {PRUNING_AMOUNT*100:.0f}% is highly recommended!")
        print(f"     → {size_reduction_compressed:.1f}% smaller (compressed), {speedup:.2f}× faster, {abs(rmse_diff):.2f}% accuracy loss")
    elif size_reduction_compressed > 10 and abs(rmse_diff) < 10:
        print(f"\n  👍 Pruning is viable with acceptable trade-offs")
        print(f"     → {size_reduction_compressed:.1f}% smaller (compressed), {speedup:.2f}× faster, {abs(rmse_diff):.2f}% accuracy impact")
    else:
        print(f"\n  ⚠️  Pruning results are moderate")
        print(f"     → {size_reduction_compressed:.1f}% reduction or {abs(rmse_diff):.2f}% accuracy loss")
    
    print("=" * 80)
    
    # Summary
    print("\n📄 SUMMARY")
    print("=" * 80)
    print(f"Original model:           {original_size:.2f} MB, {original_time:.2f}ms, RMSE={original_rmse:.4f}")
    print(f"Pruned (uncompressed):    {pruned_size:.2f} MB, {pruned_time:.2f}ms, RMSE={pruned_rmse:.4f}")
    print(f"Pruned (gzip compressed): {pruned_compressed_size:.2f} MB (from sparse tensors)")
    print(f"Pruned (pickle):          {pruned_pkl_size:.2f} MB")
    print(f"Improvements:")
    print(f"  • Speed:    {(1-pruned_time/original_time)*100:+.1f}% ({speedup:.2f}×)")
    print(f"  • Accuracy: {rmse_diff:+.2f}% RMSE change")
    print(f"  • Size:     {size_reduction_compressed:+.1f}% (with gzip compression)")
    print(f"Pruned model files:")
    print(f"  • Uncompressed: {pruned_state_path}")
    print(f"  • Compressed:   {pruned_compressed_path}")
    print(f"  • Pickle:       {pruned_pkl_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
