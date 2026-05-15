"""
Generate a C header (model_data.h) from a .tflite model for Arduino IDE.

Usage:
    python quantization/generate_model_header.py \
      --input model/arduino/matr1_cnn_int8.tflite \
      --output model/arduino/model_data.h

Optional:
    --var-name matr1_cnn_int8_tflite

This script prefers xxd -i when available, and falls back to a pure Python
writer producing the same common format used by TFLite Micro examples.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path


def sanitize_c_identifier(name: str) -> str:
    """Convert a filename or custom name to a valid C identifier."""
    cleaned = re.sub(r"[^0-9a-zA-Z_]", "_", name)
    if not cleaned:
        cleaned = "model_data"
    if cleaned[0].isdigit():
        cleaned = "_" + cleaned
    return cleaned


def generate_with_xxd(input_path: Path, output_path: Path) -> bool:
    """Generate header using xxd -i if available."""
    xxd = shutil.which("xxd")
    if not xxd:
        return False

    # Run in the model directory so xxd uses a short symbol name based on filename.
    cmd = [xxd, "-i", input_path.name]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(input_path.parent))
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "xxd failed")

    output_path.write_text(proc.stdout, encoding="utf-8")
    # xxd emits `unsigned char` and `unsigned int` — add `const` so the
    # array lives in flash (not DRAM) on ESP32/AVR targets.
    text = output_path.read_text(encoding="utf-8")
    text = text.replace("unsigned char ", "const unsigned char ")
    text = text.replace("unsigned int ", "const unsigned int ")
    output_path.write_text(text, encoding="utf-8")
    return True


def generate_with_python(input_path: Path, output_path: Path, var_name: str | None) -> None:
    """Generate header using a pure Python formatter."""
    data = input_path.read_bytes()

    if var_name is None:
        var_name = sanitize_c_identifier(input_path.name)
    else:
        var_name = sanitize_c_identifier(var_name)

    len_name = f"{var_name}_len"

    lines: list[str] = []
    lines.append("#pragma once")
    lines.append("")
    lines.append("#include <stdint.h>")
    lines.append("")
    lines.append(f"const unsigned char {var_name}[] = {{")

    row: list[str] = []
    for idx, b in enumerate(data, start=1):
        row.append(f"0x{b:02x}")
        if len(row) == 12 or idx == len(data):
            lines.append("  " + ", ".join(row) + ("," if idx != len(data) else ""))
            row = []

    lines.append("};")
    lines.append(f"const unsigned int {len_name} = {len(data)}u;")
    lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate model_data.h from a TFLite file")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("model/arduino/matr1_cnn_int8.tflite"),
        help="Path to input .tflite model",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("model/arduino/model_data.h"),
        help="Path to output header",
    )
    parser.add_argument(
        "--var-name",
        type=str,
        default=None,
        help="Optional C variable name for the model array",
    )
    args = parser.parse_args()

    input_path = args.input.resolve()
    output_path = args.output.resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input model not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    used_xxd = generate_with_xxd(input_path, output_path)
    if not used_xxd:
        generate_with_python(input_path, output_path, args.var_name)

    mode = "xxd" if used_xxd else "python"
    print(f"Header generated with {mode}: {output_path}")


if __name__ == "__main__":
    main()
