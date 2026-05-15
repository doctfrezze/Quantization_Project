"""
Dynamic Quantization for SimpleMATR1CNN model.

Applies INT8 quantization to reduce model size and improve inference speed
without retraining. Works well for CPU inference.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.ao.quantization import quantize_dynamic

# Add parent directory to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.export_cnn import SimpleMATR1CNN


def get_model_size(model: nn.Module) -> float:
    """
    Calculate model size in MB.
    
    Computes the total memory footprint by summing:
    - Parameter size (weights and biases)
    - Buffer size (running statistics, etc.)
    
    Args:
        model: PyTorch model
        
    Returns:
        Model size in megabytes (MB)
    """
    param_size = 0
    buffer_size = 0
    
    # Calculate total size of all model parameters
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    # Calculate total size of all model buffers (e.g., batch norm stats)
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    # Convert bytes to MB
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


def apply_dynamic_quantization(model: nn.Module) -> nn.Module:
    """
    Apply dynamic quantization to the model.
    
    Dynamic quantization:
    - Converts weights from FP32 to INT8 at initialization
    - Activations remain in FP32, converted to INT8 during inference
    - Requires NO retraining (post-training quantization)
    - Best for CPU inference workloads
    
    Quantized layers: Conv2d and Linear (main compute-heavy layers)
    
    Expected benefits:
    - Model size reduction: ~75% (4x compression)
    - Inference speed: ~2-3x faster on CPU
    - Accuracy loss: typically <1% for this architecture
    
    Args:
        model: Trained PyTorch model (should be in eval mode)
        
    Returns:
        Quantized model (quantization parameters stored internally)
    """
    print("Applying dynamic quantization...")
    
    # Configure the quantization backend engine
    # Must be set before calling quantize_dynamic
    torch.backends.quantized.engine = 'qnnpack'
    
    # Apply INT8 quantization using the modern PyTorch API
    # Quantize both Conv2d and Linear layers for maximum compression
    # Conv2d layers typically contain most of the parameters in CNNs
    quantized_model = quantize_dynamic(
        model,
        qconfig_spec={torch.nn.Linear, torch.nn.Conv2d},  # Quantize both layer types
        dtype=torch.qint8  # Target integer type (8-bit signed int)
    )
    
    return quantized_model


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
    model.eval()  # Set model to evaluation mode (disables dropout, etc.)
    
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
    Main quantization pipeline.
    
    Orchestrates the complete workflow:
    1. Load the original trained model from checkpoint
    2. Benchmark original model performance (size + latency)
    3. Apply dynamic INT8 quantization
    4. Benchmark quantized model performance
    5. Save quantized model to disk
    6. Display comparison metrics (compression ratio, speedup)
    """
    
    model_dir = PROJECT_ROOT / "model"
    
    print("=" * 70)
    print("DYNAMIC QUANTIZATION FOR SimpleMATR1CNN")
    print("=" * 70)
    
    # ============================================================================
    # Step 1: Load the original trained model
    # ============================================================================
    print("\n[1/4] Loading original model...")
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
    
    # Analyze layer composition to understand quantization impact
    print("\n  Layer composition:")
    layer_analysis = analyze_model_layers(model)
    total_params = sum(layer_analysis.values())
    for layer_type, param_count in sorted(layer_analysis.items(), key=lambda x: x[1], reverse=True):
        pct = 100 * param_count / total_params if total_params > 0 else 0
        print(f"    - {layer_type}: {param_count:,} params ({pct:.1f}%)")
    
    # ============================================================================
    # Step 2: Benchmark original model inference
    # ============================================================================
    print("\n[2/4] Testing original model inference...")
    original_time = test_inference(model, device='cpu')
    print(f"✓ Average inference time: {original_time*1000:.2f} ms")
    
    # ============================================================================
    # Step 3: Apply dynamic quantization
    # ============================================================================
    print("\n[3/4] Applying dynamic quantization (INT8)...")
    quantized_model = apply_dynamic_quantization(model)
    print("✓ Quantization applied successfully")
    
    # Measure quantized model statistics
    quantized_size = get_model_size(quantized_model)
    size_reduction_pct = 100 * (1 - quantized_size/original_size)
    compression_ratio = original_size/quantized_size
    print(f"  - Quantized Size: {quantized_size:.2f} MB")
    print(f"  - Size reduction: {size_reduction_pct:.1f}%")
    print(f"  - Compression ratio: {compression_ratio:.2f}×")
    
    # ============================================================================
    # Step 4: Benchmark quantized model inference
    # ============================================================================
    print("\n[4/4] Testing quantized model inference...")
    quantized_time = test_inference(quantized_model, device='cpu')
    print(f"✓ Average inference time: {quantized_time*1000:.2f} ms")
    speedup = original_time/quantized_time
    print(f"  - Speedup: {speedup:.2f}×")
    
    # ============================================================================
    # Step 5: Save quantized model
    # ============================================================================
    print("\n[5/5] Saving quantized model...")
    quantized_path = model_dir / "matr1_cnn_dynamic_quantized.pt"
    torch.save(quantized_model.state_dict(), quantized_path)
    print(f"✓ Saved to: {quantized_path}")
    
    # ============================================================================
    # Summary Report
    # ============================================================================
    print("\n" + "=" * 70)
    print("QUANTIZATION SUMMARY")
    print("=" * 70)
    print(f"Original size:       {original_size:.2f} MB")
    print(f"Quantized size:      {quantized_size:.2f} MB")
    print(f"Size reduction:      {size_reduction_pct:.1f}%")
    print(f"Compression ratio:   {compression_ratio:.2f}×")
    print(f"")
    print(f"Original latency:    {original_time*1000:.2f} ms")
    print(f"Quantized latency:   {quantized_time*1000:.2f} ms")
    print(f"Speedup:             {speedup:.2f}×")
    print("=" * 70)
    
    # Additional notes on quantization effectiveness
    print("\nNotes on quantization effectiveness:")
    print("- Dynamic quantization converts FP32 weights to INT8 (reduces precision)")
    print("- Impact depends heavily on layer types and model architecture")
    print("- For small models (<2 MB), overhead from metadata may limit compression")
    print("- Static quantization (QAT) may provide better compression for this model")
    print("- Latency improvements come from reduced memory bandwidth, not just size")


if __name__ == "__main__":
    main()
