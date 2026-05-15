#!/usr/bin/env python3
"""
Create a pickle package for the Static Quantized model.

Similar to matr1_cnn_package.pkl but for the static quantized version.
Enables easy distribution and deployment of the quantized model.
"""

import sys
from pathlib import Path
import torch
import pickle
import json

# Add parent directory to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.export_cnn import SimpleMATR1CNN


def package_static_quantized_model():
    """
    Create a pickle package for the static quantized model.
    
    Package structure:
    {
        "model_name": "SimpleMATR1CNN-Static-Quantized",
        "quantization_type": "Static INT8",
        "input_shape": (1, 100, 1000),
        "arch_params": {...},
        "layers_info": [...],
        "state_dict": {...},  # Quantized weights
        "label_transform": {...},
        "original_size_mb": 1.09,
        "quantized_size_mb": 0.28,
    }
    """
    
    model_dir = PROJECT_ROOT / "model"
    data_dir = PROJECT_ROOT / "data"
    
    print("=" * 80)
    print("CREATING STATIC QUANTIZED MODEL PACKAGE")
    print("=" * 80)
    
    # ============================================================================
    # Load original model for architecture info
    # ============================================================================
    print("\n[1/3] Loading original model for metadata...")
    try:
        original_model = SimpleMATR1CNN(in_channels=1, channels=16, input_height=100, input_width=1000)
        state_dict_path = model_dir / "matr1_cnn_state_dict.pt"
        original_model.load_state_dict(torch.load(state_dict_path, map_location='cpu'))
        original_size_mb = state_dict_path.stat().st_size / 1024 / 1024
        print(f"✓ Original model loaded")
        print(f"  - Size: {original_size_mb:.2f} MB")
    except Exception as e:
        print(f"❌ Error loading original model: {e}")
        return
    
    # ============================================================================
    # Load label transform
    # ============================================================================
    print("\n[2/3] Loading label transformation parameters...")
    try:
        with open(data_dir / "label_transform.json") as f:
            label_transform = json.load(f)
        print(f"✓ Label transform loaded")
        print(f"  - mean_log: {label_transform['mean_log']:.6f}")
        print(f"  - std_log: {label_transform['std_log']:.6f}")
    except Exception as e:
        print(f"❌ Error loading label transform: {e}")
        return
    
    # ============================================================================
    # Try to load static quantized model
    # ============================================================================
    print("\n[3/3] Loading static quantized model state dict...")
    quantized_path = model_dir / "matr1_cnn_static_quantized.pt"
    
    if not quantized_path.exists():
        print(f"❌ Static quantized model not found: {quantized_path}")
        print("   Run: python quantization/Static_quantization.py")
        return
    
    try:
        quantized_state_dict = torch.load(quantized_path, map_location='cpu')
        quantized_size_mb = quantized_path.stat().st_size / 1024 / 1024
        print(f"✓ Static quantized state dict loaded")
        print(f"  - Size: {quantized_size_mb:.2f} MB")
        print(f"  - Compression: {quantized_size_mb/original_size_mb*100:.1f}% of original")
    except Exception as e:
        print(f"❌ Error loading quantized state dict: {e}")
        return
    
    # ============================================================================
    # Create package
    # ============================================================================
    print("\n[4/4] Creating package...")
    
    # Get architecture parameters from original model
    arch_params = {
        "in_channels": 1,
        "channels": 16,
        "input_height": 100,
        "input_width": 1000,
        "kernel_size": 3,
    }
    
    # Build layers info
    layers_info = []
    for name, module in original_model.named_modules():
        if name != '':
            layer_type = module.__class__.__name__
            if hasattr(module, 'weight') and module.weight is not None:
                weight_shape = tuple(module.weight.shape)
                param_count = module.weight.numel()
                if hasattr(module, 'bias') and module.bias is not None:
                    param_count += module.bias.numel()
                layers_info.append({
                    "name": name,
                    "type": layer_type,
                    "weight_shape": weight_shape,
                    "param_count": param_count,
                })
    
    # Create package dictionary
    package = {
        "model_name": "SimpleMATR1CNN-Static-Quantized",
        "quantization_type": "Static INT8 Quantization",
        "quantization_info": {
            "description": "INT8 static quantization using torch.quantization.prepare/convert",
            "backend": "qnnpack",
            "dtype": "int8",
        },
        "input_shape": (1, 100, 1000),
        "arch_params": arch_params,
        "layers_info": layers_info,
        "state_dict": quantized_state_dict,
        "label_transform": label_transform,
        "model_sizes": {
            "original_mb": original_size_mb,
            "quantized_mb": quantized_size_mb,
            "reduction_percent": 100 * (1 - quantized_size_mb / original_size_mb),
            "compression_ratio": original_size_mb / quantized_size_mb,
        },
    }
    
    # Save package
    package_path = model_dir / "matr1_cnn_static_quantized_package.pkl"
    try:
        with open(package_path, "wb") as f:
            pickle.dump(package, f)
        print(f"✓ Package created successfully")
        print(f"  - Saved to: {package_path}")
        print(f"  - Package size: {package_path.stat().st_size / 1024 / 1024:.2f} MB")
    except Exception as e:
        print(f"❌ Error saving package: {e}")
        return
    
    # ============================================================================
    # Summary
    # ============================================================================
    print("\n" + "=" * 80)
    print("PACKAGE SUMMARY")
    print("=" * 80)
    print(f"Model name:             {package['model_name']}")
    print(f"Quantization type:      {package['quantization_type']}")
    print(f"Input shape:            {package['input_shape']}")
    print(f"Number of layers:       {len(layers_info)}")
    print(f"\nOriginal size:          {original_size_mb:.2f} MB")
    print(f"Quantized size:         {quantized_size_mb:.2f} MB")
    print(f"Compression ratio:      {package['model_sizes']['compression_ratio']:.2f}×")
    print(f"Size reduction:         {package['model_sizes']['reduction_percent']:.1f}%")
    print(f"\nPackage file:           {package_path}")
    print(f"Package size:           {package_path.stat().st_size / 1024 / 1024:.2f} MB")
    print("=" * 80)
    
    print("\n✅ Package creation complete!")
    print(f"   Can be loaded with: load_cnn.py variants or custom loading code")
    print(f"   Package contains all quantized weights + metadata for deployment")


if __name__ == "__main__":
    package_static_quantized_model()
