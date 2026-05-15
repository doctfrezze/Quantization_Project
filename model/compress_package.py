#!/usr/bin/env python3
"""
Compress the matr1_cnn_package.pkl file using gzip for distribution.

Creates a compressed version for easier deployment and transfer.
"""

import gzip
from pathlib import Path
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def compress_package():
    """Compress the matr1_cnn_package.pkl file."""
    
    model_dir = PROJECT_ROOT / "model"
    
    original_path = model_dir / "matr1_cnn_package.pkl"
    compressed_path = model_dir / "matr1_cnn_package.pkl.gz"
    
    print("=" * 80)
    print("COMPRESSING matr1_cnn_package.pkl")
    print("=" * 80)
    
    # Check if original exists
    if not original_path.exists():
        print(f"❌ Original file not found: {original_path}")
        return
    
    original_size = original_path.stat().st_size / 1024 / 1024
    print(f"\n[1/3] Original file:")
    print(f"  Path: {original_path}")
    print(f"  Size: {original_size:.2f} MB")
    
    # Compress
    print(f"\n[2/3] Compressing with gzip...")
    try:
        with open(original_path, 'rb') as f_in:
            with gzip.open(compressed_path, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
        print(f"  ✓ Compression complete")
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return
    
    # Measure result
    print(f"\n[3/3] Compressed file:")
    compressed_size = compressed_path.stat().st_size / 1024 / 1024
    print(f"  Path: {compressed_path}")
    print(f"  Size: {compressed_size:.2f} MB")
    
    # Calculate compression ratio
    reduction = 100 * (1 - compressed_size / original_size)
    ratio = original_size / compressed_size
    
    print("\n" + "=" * 80)
    print("COMPRESSION SUMMARY")
    print("=" * 80)
    print(f"Original size:        {original_size:.2f} MB")
    print(f"Compressed size:      {compressed_size:.2f} MB")
    print(f"Space saved:          {original_size - compressed_size:.2f} MB")
    print(f"Reduction:            {reduction:.1f}%")
    print(f"Compression ratio:    {ratio:.2f}×")
    print("=" * 80)
    
    print(f"\n✅ Compressed package ready for distribution!")
    print(f"   Original:   {original_path.name}")
    print(f"   Compressed: {compressed_path.name}")
    print(f"\nTo decompress:")
    print(f"   import gzip; gzip.open('matr1_cnn_package.pkl.gz').read()")


if __name__ == "__main__":
    compress_package()
