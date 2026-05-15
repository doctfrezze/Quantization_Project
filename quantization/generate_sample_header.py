"""
Generate sample_data.h for Arduino/TFLite Micro from X_test.

The sample is quantized using input scale/zero-point found in
model/arduino/matr1_cnn_int8_metadata.json.

Important:
- During model conversion, calibration data was normalized to [0, 1] using
  global min/max of X_train.
- This script applies the same normalization before quantization.

Usage:
    python quantization/generate_sample_header.py

Optional:
    python quantization/generate_sample_header.py --index 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def quantize_tensor(x: np.ndarray, scale: float, zero_point: int, dtype_name: str) -> np.ndarray:
    """Quantize float tensor using TFLite affine quantization for the target dtype."""
    if scale <= 0:
        raise ValueError(f"Invalid input scale: {scale}")

    q = np.round(x / scale + zero_point)
    dtype_name = dtype_name.lower()

    if "int16" in dtype_name:
        return np.clip(q, -32768, 32767).astype(np.int16)
    if "int8" in dtype_name:
        return np.clip(q, -128, 127).astype(np.int8)
    if "uint8" in dtype_name:
        return np.clip(q, 0, 255).astype(np.uint8)

    raise ValueError(f"Unsupported quantized dtype in metadata: {dtype_name}")


def c_type_for_numpy_dtype(dtype: np.dtype) -> str:
    """Map numpy dtype to C integer type used in the header."""
    if dtype == np.int16:
        return "int16_t"
    if dtype == np.int8:
        return "int8_t"
    if dtype == np.uint8:
        return "uint8_t"
    raise ValueError(f"Unsupported dtype for header generation: {dtype}")


def write_header(output_path: Path, q_sample: np.ndarray, index: int, y_true: float | None) -> None:
    """Write C header containing quantized sample tensor."""
    flat = q_sample.reshape(-1)
    c_type = c_type_for_numpy_dtype(q_sample.dtype)
    quant_bits = int(q_sample.dtype.itemsize * 8)

    lines: list[str] = []
    lines.append("#pragma once")
    lines.append("")
    lines.append("#include <stdint.h>")
    lines.append("")
    lines.append(f"// Quantized sample from X_test[{index}]")
    if y_true is not None:
        lines.append(f"// Reference y_test[{index}] = {y_true:.6f}")
    lines.append("// Shape expected by model input: [1, 100, 1000, 1] (NHWC)")
    lines.append(f"constexpr int sample_data_quant_bits = {quant_bits};")
    lines.append(f"const {c_type} sample_data[] = {{")

    row: list[str] = []
    for i, v in enumerate(flat, start=1):
        row.append(str(int(v)))
        if len(row) == 20 or i == len(flat):
            suffix = "," if i != len(flat) else ""
            lines.append("  " + ", ".join(row) + suffix)
            row = []

    lines.append("};")
    lines.append(f"const unsigned int sample_data_len = {len(flat)}u;")
    lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sample_data.h from X_test")
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Sample index in X_test.npy",
    )
    parser.add_argument(
        "--x-test",
        type=Path,
        default=Path("data/X_test.npy"),
        help="Path to X_test.npy",
    )
    parser.add_argument(
        "--x-train",
        type=Path,
        default=Path("data/X_train.npy"),
        help="Path to X_train.npy (used for normalization min/max)",
    )
    parser.add_argument(
        "--y-test",
        type=Path,
        default=Path("data/y_test.npy"),
        help="Path to y_test.npy (optional reference value)",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("model/arduino/matr1_cnn_int8_metadata.json"),
        help="Path to TFLite quantization metadata json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("model/arduino/sample_data.h"),
        help="Path to generated sample_data.h",
    )
    args = parser.parse_args()

    x_test = np.load(args.x_test).astype(np.float32)
    x_train = np.load(args.x_train).astype(np.float32)

    if args.index < 0 or args.index >= len(x_test):
        raise IndexError(f"Index out of range: {args.index}, X_test has {len(x_test)} samples")

    if x_test.ndim != 3 or x_test.shape[1:] != (100, 1000):
        raise ValueError(f"Unexpected X_test shape: {x_test.shape}, expected (N, 100, 1000)")

    meta = json.loads(args.metadata.read_text(encoding="utf-8"))
    in_scale = float(meta["input"]["scale"])
    in_zero_point = int(meta["input"]["zero_point"])
    in_dtype = str(meta["input"]["dtype"])

    # Match conversion preprocessing used for quantization calibration.
    x_min = float(np.min(x_train))
    x_max = float(np.max(x_train))
    if x_max > x_min:
        sample_norm = (x_test[args.index] - x_min) / (x_max - x_min)
    else:
        sample_norm = np.zeros_like(x_test[args.index], dtype=np.float32)

    # Convert to NHWC with C=1 for TFLite Micro input convention used here.
    sample_nhwc = np.expand_dims(sample_norm, axis=-1)

    q_sample = quantize_tensor(sample_nhwc, scale=in_scale, zero_point=in_zero_point, dtype_name=in_dtype)

    y_true = None
    if args.y_test.exists():
        y_test = np.load(args.y_test).astype(np.float32)
        if args.index < len(y_test):
            y_true = float(y_test[args.index])

    write_header(args.output, q_sample, index=args.index, y_true=y_true)

    print(f"Generated: {args.output.resolve()}")
    print(f"Input quantization: dtype={in_dtype}, scale={in_scale}, zero_point={in_zero_point}")
    print(f"Sample shape written: {q_sample.shape}, len={q_sample.size}")


if __name__ == "__main__":
    main()
