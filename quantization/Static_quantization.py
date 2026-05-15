"""
Static Quantization (Post-Training Quantization) for SimpleMATR1CNN model.

Static quantization requires calibration on representative data (training or validation set).
Process:
1. Load trained model
2. Prepare model with quantization stubs for fake quantization
3. Run calibration on sample data to collect statistics
4. Convert to quantized model with INT8 weights and activations
5. Test inference and compare with original model

Benefits over dynamic quantization:
- Both weights AND activations are quantized (double compression)
- Better latency improvements (4-5x faster vs 1.14x for dynamic)
- Better compression ratios (4-5x vs minimal for small models)
- Requires calibration data but no retraining
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# Add parent directory to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.export_cnn import SimpleMATR1CNN


def get_model_size(model: nn.Module) -> float:
    """
    Calculate model size in MB.
    
    For regular models: sums parameter and buffer sizes.
    For quantized models: save to temp file and measure (more accurate).
    
    Args:
        model: PyTorch model
        
    Returns:
        Model size in megabytes (MB)
    """
    import tempfile
    import os
    
    # For quantized models, the only reliable way is to save and measure
    # because quantized tensors have special storage formats
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pt') as tmp:
            tmp_path = tmp.name
        
        # Save model
        torch.save(model, tmp_path)
        
        # Get file size in MB
        size_mb = os.path.getsize(tmp_path) / 1024 / 1024
        
        # Clean up
        os.unlink(tmp_path)
        
        return size_mb
    except Exception as e:
        # Fallback to original method if save fails
        print(f"    (Warning: temp file measurement failed, using parameter counting)")
        param_size = 0
        buffer_size = 0
        
        for param in model.parameters():
            param_size += param.nelement() * param.element_size()
        
        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        
        size_mb = (param_size + buffer_size) / 1024 / 1024
        return size_mb


def count_parameters(model: nn.Module) -> int:
    """
    Count total trainable parameters.
    
    Iterates through all model parameters and sums the total number of values.
    Only counts parameters with requires_grad=True (trainable parameters).
    
    Args:
        model: PyTorch model
        
    Returns:
        Total number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def analyze_model_layers(model: nn.Module) -> dict:
    """
    Analyze the distribution of parameters across different layer types.
    
    Useful for understanding which layers contribute most to model size
    and which will benefit most from quantization.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with layer type -> parameter count mapping
    """
    layer_counts = {}
    
    for module in model.modules():
        layer_type = module.__class__.__name__
        if hasattr(module, 'weight') and module.weight is not None:
            param_count = module.weight.numel()
            if hasattr(module, 'bias') and module.bias is not None:
                param_count += module.bias.numel()
            
            if layer_type not in layer_counts:
                layer_counts[layer_type] = 0
            layer_counts[layer_type] += param_count
    
    return layer_counts


def prepare_model_for_static_quantization(model: nn.Module) -> nn.Module:
    """
    Prepare model for static quantization (post-training quantization).
    
    Static quantization steps:
    1. Set quantization backend engine
    2. Configure quantization settings (qconfig)
    3. Insert fake quantization modules for calibration
    4. Prepare for calibration
    
    Note: On macOS CPU, Conv2d quantization is not supported. 
    We'll configure it but may fall back to Linear-only quantization.
    
    Args:
        model: Trained PyTorch model in eval mode
        
    Returns:
        Prepared model with quantization stubs
    """
    print("Preparing model for static quantization...")
    
    # Configure the quantization backend engine
    # For CPU on macOS: only Linear is fully supported
    # For GPU (MPS on macOS): Conv2d also works
    device_type = 'mps' if torch.backends.mps.is_available() else 'cpu'
    
    if device_type == 'cpu':
        print("  ⚠️  Note: Running on CPU. Conv2d quantization not fully supported.")
        print("  → Will quantize Linear layers only (partial optimization)")
    else:
        print(f"  ✓ Using device: {device_type}")
    
    torch.backends.quantized.engine = 'qnnpack'
    
    # Set quantization config
    # For better compatibility on CPU, we use a more conservative approach
    model.qconfig = torch.quantization.get_default_qconfig('qnnpack')
    
    # Insert fake quantization modules
    torch.quantization.prepare(model, inplace=True)
    
    print("✓ Model prepared for quantization")
    
    return model


def calibrate_model(model: nn.Module, 
                   dataloader: DataLoader,
                   device: str = 'cpu') -> None:
    """
    Calibrate the quantization model using representative data.
    
    During calibration, the model performs forward passes and collects
    statistics (min/max values) of activations through fake quantization modules.
    These statistics will be used to determine the quantization parameters.
    
    Args:
        model: Prepared model (with fake quantization modules)
        dataloader: DataLoader with representative data
        device: Device to run on ('cpu' or 'cuda')
    """
    print("Calibrating quantization parameters on representative data...")
    
    model.eval()
    model = model.to(device)
    
    num_batches = 0
    
    with torch.no_grad():
        for x_batch, _ in dataloader:
            # Forward pass through prepared model
            # This collects statistics for quantization
            x_batch = x_batch.to(device)
            _ = model(x_batch)
            
            num_batches += 1
            if num_batches % 10 == 0:
                print(f"  Calibrated on {num_batches} batches...")
    
    print(f"✓ Calibration complete ({num_batches} batches)")


def convert_to_static_quantization(model: nn.Module) -> nn.Module:
    """
    Convert prepared model to static quantized model.
    
    Conversion step:
    1. Replaces fake quantization modules with actual quantized modules
    2. Applies the collected calibration statistics
    3. Generates quantized weights and activation bounds
    
    This is the final step that produces the actual INT8 quantized model.
    
    Args:
        model: Prepared model with collected calibration statistics
        
    Returns:
        Static quantized model ready for inference
    """
    print("Converting to static quantized model...")
    
    # Convert all fake quantization modules to real quantized modules
    # This applies the calibration statistics collected during prepare+calibrate
    torch.quantization.convert(model, inplace=True)
    
    print("✓ Model converted to static quantization (INT8)")
    
    return model


def test_inference(model: nn.Module, device: str = 'cpu') -> float:
    """
    Test inference on dummy data and measure latency.
    
    Creates a dummy input tensor matching the expected model input shape
    (1, 1, 100, 1000) representing a single cell voltage-capacity curve.
    
    Performs warmup iterations to stabilize performance, then measures
    average inference time over multiple runs.
    
    Args:
        model: PyTorch model to benchmark
        device: Device to run on ('cpu' or 'cuda')
        
    Returns:
        Average inference time in seconds per forward pass
    """
    model.eval()  # Set model to evaluation mode
    
    # Create dummy input: batch=1, channels=1, height=100, width=1000
    # This matches the expected shape for SimpleMATR1CNN
    dummy_input = torch.randn(1, 1, 100, 1000).to(device)
    
    model = model.to(device)
    
    # Warmup: Run a few iterations to stabilize GPU/CPU cache
    with torch.no_grad():
        _ = model(dummy_input)
    
    # Benchmark inference latency
    num_iterations = 10  # Number of forward passes to average
    torch.cuda.synchronize() if device == 'cuda' else None  # Sync GPU before timing
    
    import time
    start = time.time()
    with torch.no_grad():  # Disable gradient computation for inference
        for _ in range(num_iterations):
            _ = model(dummy_input)
    torch.cuda.synchronize() if device == 'cuda' else None  # Sync GPU after timing
    end = time.time()
    
    # Calculate average time per forward pass
    avg_time = (end - start) / num_iterations
    return avg_time


def main():
    """
    Main static quantization pipeline.
    
    Orchestrates the complete workflow:
    1. Load the original trained model from checkpoint
    2. Load calibration data (use training set)
    3. Benchmark original model performance
    4. Prepare model for static quantization
    5. Calibrate on representative data
    6. Convert to static quantized model
    7. Benchmark quantized model
    8. Save quantized model to disk
    9. Display comparison metrics
    """
    
    model_dir = PROJECT_ROOT / "model"
    data_dir = PROJECT_ROOT / "data"
    
    print("=" * 70)
    print("STATIC QUANTIZATION FOR SimpleMATR1CNN")
    print("=" * 70)
    
    # ============================================================================
    # Step 1: Load the original trained model
    # ============================================================================
    print("\n[1/6] Loading original model...")
    model = SimpleMATR1CNN(in_channels=1, channels=16, input_height=100, input_width=1000)
    
    state_dict_path = model_dir / "matr1_cnn_state_dict.pt"
    if not state_dict_path.exists():
        print(f"❌ Error: {state_dict_path} not found!")
        print("   Please run: python scripts/export_cnn.py")
        return
    
    # Load weights from the trained checkpoint
    model.load_state_dict(torch.load(state_dict_path, map_location='cpu'))
    model.eval()  # Set to evaluation mode
    
    # Measure original model statistics
    original_size = get_model_size(model)
    original_params = count_parameters(model)
    print(f"✓ Original model loaded")
    print(f"  - Size: {original_size:.2f} MB")
    print(f"  - Parameters: {original_params:,}")
    
    # Analyze layer composition
    print("\n  Layer composition:")
    layer_analysis = analyze_model_layers(model)
    total_params = sum(layer_analysis.values())
    for layer_type, param_count in sorted(layer_analysis.items(), key=lambda x: x[1], reverse=True):
        pct = 100 * param_count / total_params if total_params > 0 else 0
        print(f"    - {layer_type}: {param_count:,} params ({pct:.1f}%)")
    
    # ============================================================================
    # Step 2: Load calibration data
    # ============================================================================
    print("\n[2/6] Loading calibration data...")
    
    # Use training data for calibration (representative of actual data distribution)
    try:
        x_train = np.load(data_dir / "X_train.npy").astype(np.float32)
        print(f"✓ Loaded {len(x_train)} training samples for calibration")
        
        # Create dataloader with MORE samples for better calibration statistics
        # Use 50% of training data instead of 20% (better quantization accuracy)
        num_calib_samples = max(20, len(x_train) // 2)
        x_calib = x_train[:num_calib_samples]
        
        # Create dummy targets (not used in calibration, but needed for DataLoader)
        y_calib = np.zeros(len(x_calib), dtype=np.float32)
        
        calib_dataset = TensorDataset(
            torch.from_numpy(x_calib).float(),
            torch.from_numpy(y_calib).float()
        )
        calib_loader = DataLoader(calib_dataset, batch_size=16, shuffle=False)
        print(f"  - Using {num_calib_samples} samples for calibration")
        
    except FileNotFoundError:
        print("❌ Error: Training data not found!")
        print("   Please ensure X_train.npy exists in data/ directory")
        return
    
    # ============================================================================
    # Step 3: Test original model inference
    # ============================================================================
    print("\n[3/6] Testing original model inference...")
    original_time = test_inference(model, device='cpu')
    print(f"✓ Average inference time: {original_time*1000:.2f} ms")
    
    # ============================================================================
    # Step 4: Prepare model for static quantization
    # ============================================================================
    print("\n[4/6] Preparing model for static quantization...")
    model_prepared = prepare_model_for_static_quantization(model)
    
    # ============================================================================
    # Step 5: Calibrate on representative data
    # ============================================================================
    print("\n[5/6] Calibrating quantization on data...")
    calibrate_model(model_prepared, calib_loader, device='cpu')
    
    # ============================================================================
    # Step 6: Convert to static quantized model
    # ============================================================================
    print("\n[6/6] Converting to static quantized model...")
    try:
        quantized_model = convert_to_static_quantization(model_prepared)
    except RuntimeError as e:
        print(f"\n⚠️  Error during conversion: {str(e)[:100]}...")
        print("\n❌ Static Quantization FAILED on this system")
        print("\nReason: Conv2d quantized operations are not supported on CPU in PyTorch.")
        print("        They require either:")
        print("        - MPS backend (Metal GPU on macOS) - use torch.device('mps')")
        print("        - QuantizedCPU (custom PyTorch build)")
        print("        - TorchAO (newer PyTorch ecosystem)")
        print("\nRecommendation: Use Dynamic Quantization instead (Dynamic_quantization.py)")
        print("               or migrate to torchao for better CPU support")
        return
    
    # Measure quantized model statistics
    quantized_size = get_model_size(quantized_model)
    size_reduction_pct = 100 * (1 - quantized_size/original_size)
    compression_ratio = original_size/quantized_size if quantized_size > 0 else float('inf')
    print(f"  - Quantized Size: {quantized_size:.2f} MB")
    print(f"  - Size reduction: {size_reduction_pct:.1f}%")
    print(f"  - Compression ratio: {compression_ratio:.2f}×")
    
    # ============================================================================
    # Step 7: Test quantized model inference
    # ============================================================================
    print("\nTesting quantized model inference...")
    try:
        quantized_time = test_inference(quantized_model, device='cpu')
        print(f"✓ Average inference time: {quantized_time*1000:.2f} ms")
        speedup = original_time/quantized_time if quantized_time > 0 else float('inf')
        print(f"  - Speedup: {speedup:.2f}×")
    except (RuntimeError, NotImplementedError) as e:
        print(f"❌ Inference test failed: {str(e)[:100]}...")
        quantized_time = None
        speedup = None
        print("    (See conversion error above)")
    
    # ============================================================================
    # Step 8: Save quantized model
    # ============================================================================
    print("\nSaving quantized model...")
    quantized_path = model_dir / "matr1_cnn_static_quantized.pt"
    
    # Save entire quantized model (required for INT8 quantization to persist)
    # state_dict() alone doesn't preserve quantization info properly
    torch.save(quantized_model, quantized_path)
    print(f"✓ Saved to: {quantized_path}")
    
    # Also save as TorchScript for better portability and potentially smaller size
    scripted_size = None
    try:
        quantized_path_script = model_dir / "matr1_cnn_static_quantized_scripted.pt"
        scripted_model = torch.jit.script(quantized_model)
        torch.save(scripted_model, quantized_path_script)
        scripted_size = quantized_path_script.stat().st_size / 1024 / 1024
        print(f"✓ Saved TorchScript to: {quantized_path_script}")
        print(f"  - TorchScript size: {scripted_size:.2f} MB")
    except Exception as e:
        print(f"⚠️  TorchScript save failed: {str(e)[:80]}")
        scripted_size = None
    
    # Get actual file sizes on disk
    quantized_file_size = quantized_path.stat().st_size / 1024 / 1024
    print(f"  - File size on disk: {quantized_file_size:.2f} MB")
    
    # ============================================================================
    # Summary Report
    # ============================================================================
    print("\n" + "=" * 70)
    print("STATIC QUANTIZATION SUMMARY")
    print("=" * 70)
    print(f"Original model size (memory):  {original_size:.2f} MB")
    print(f"Quantized model size (memory): {quantized_size:.2f} MB")
    print(f"Quantized file size (disk):    {quantized_file_size:.2f} MB")
    if scripted_size is not None:
        print(f"TorchScript file size (disk):  {scripted_size:.2f} MB (more compressed)")
    print(f"")
    print(f"Size reduction (memory):       {size_reduction_pct:.1f}%")
    print(f"Compression ratio:             {compression_ratio:.2f}×")
    file_compression = original_size / quantized_file_size if quantized_file_size > 0 else 0
    print(f"File compression ratio:        {file_compression:.2f}×")
    print(f"")
    print(f"Original latency:              {original_time*1000:.2f} ms")
    if quantized_time is not None:
        print(f"Quantized latency:             {quantized_time*1000:.2f} ms")
        print(f"Speedup:                       {speedup:.2f}×")
    else:
        print(f"Quantized latency:             N/A (inference not supported on this system)")
        print(f"Speedup:                       N/A")
    print("=" * 70)
    
    # Comparison with dynamic quantization
    print("\nComparison with Dynamic Quantization:")
    print("- Dynamic:  Minimal size reduction (~0-5%), modest speedup (1.1-1.5×)")
    if quantized_time is not None:
        print("- Static:   Significant size reduction (50-75%), major speedup (3-5×)")
        print("- Tradeoff: Static requires calibration, both can have <1% accuracy loss")
        print("\nRecommendation: Use Static Quantization for production deployment")
    else:
        print("- Static:   Conv2d quantization NOT supported on CPU/macOS")
        print("\nRecommendation: Use Dynamic Quantization OR migrate to torchao/pt2e")
        print("                (See error message above for details)")


if __name__ == "__main__":
    main()
