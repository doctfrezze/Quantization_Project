"""
Convert SimpleMATR1CNN (PyTorch) to full INT8 TensorFlow Lite for Arduino IDE.

Pipeline:
1) Load PyTorch state_dict
2) Export ONNX
3) Convert ONNX -> TensorFlow SavedModel via onnx2tf CLI
4) Convert SavedModel -> TFLite INT8 with representative dataset
5) Save quantization metadata (input/output scale and zero-point)

Usage:
    python quantization/convert_to_tflite_int8.py

Optional:
    python quantization/convert_to_tflite_int8.py --repr-samples 32 --opset 13

Dependencies:
    pip install torch numpy tensorflow onnx
    pip install onnx2tf
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Auto-restart with the TF-capable venv if tensorflow is not available.
# ---------------------------------------------------------------------------
try:
    import tensorflow  # noqa: F401
except ModuleNotFoundError:
    _project_root = Path(__file__).resolve().parent.parent
    _tf_python = _project_root / ".venv-tf" / "bin" / "python"
    if _tf_python.exists():
        print(
            f"[auto-restart] tensorflow absent de {sys.executable!r}, "
            f"relance avec {_tf_python}"
        )
        raise SystemExit(
            subprocess.call([str(_tf_python)] + sys.argv)
        )
    raise RuntimeError(
        "tensorflow est introuvable. Cree un venv Python 3.12 avec :\n"
        "  python3.12 -m venv .venv-tf\n"
        "  source .venv-tf/bin/activate\n"
        "  pip install tensorflow onnx onnx2tf torch numpy"
    )

import numpy as np
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ConvModule(nn.Module):
    """Convolution module used by SimpleMATR1CNN."""

    def __init__(self, din, dout, kernel_size, act_fn: str = "relu", dropout: float = 0.1):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv1 = nn.Conv2d(din, dout, kernel_size)
        self.pool1 = nn.AvgPool2d(kernel_size)
        self.conv2 = nn.Conv2d(dout, dout, kernel_size)
        self.pool2 = nn.AvgPool2d(kernel_size)
        self.act_fn = getattr(torch, act_fn)
        self.dropout = nn.Dropout2d(dropout)

    def output_shape(self, h, w):
        h, w = h - self.kernel_size[0] + 1, w - self.kernel_size[1] + 1
        h = int((h - self.kernel_size[0]) / self.kernel_size[0] + 1)
        w = int((w - self.kernel_size[1]) / self.kernel_size[1] + 1)
        h, w = h - self.kernel_size[0] + 1, w - self.kernel_size[1] + 1
        h = int((h - self.kernel_size[0]) / self.kernel_size[0] + 1)
        w = int((w - self.kernel_size[1]) / self.kernel_size[1] + 1)
        return h, w

    def forward(self, x):
        x = self.conv1(x)
        x = self.act_fn(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.act_fn(x)
        x = self.pool2(x)
        return x


class SimpleMATR1CNN(nn.Module):
    """Simple CNN architecture used in this project."""

    def __init__(
        self,
        in_channels: int = 1,
        channels: int = 16,
        input_height: int = 100,
        input_width: int = 1000,
        kernel_size: int = 5,
    ):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if input_height < kernel_size[0]:
            kernel_size = (input_height, kernel_size[0])
        if input_width < kernel_size[1]:
            kernel_size = (kernel_size[0], input_width)

        self.channels = channels
        self.encoder = ConvModule(in_channels, channels, kernel_size, act_fn="relu", dropout=0.1)
        h, w = self.encoder.output_shape(input_height, input_width)
        self.proj = nn.Conv2d(channels, channels, (h, w))
        self.fc = nn.Linear(channels, 1)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        if feature.ndim == 3:
            feature = feature.unsqueeze(1)
        x = self.encoder(feature)
        x = self.proj(x)
        x = x.view(-1, self.channels)
        x = torch.relu(x)
        x = self.fc(x).view(-1)
        return x


def run_cmd(cmd: list[str]) -> None:
    """Run a subprocess and fail fast with readable output."""
    print(f"$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise RuntimeError(f"Command failed with code {proc.returncode}: {' '.join(cmd)}")


def get_onnx2tf_command() -> list[str]:
    """Resolve the best onnx2tf launcher available in this environment.

    Priority: binary next to sys.executable (same venv) > PATH > python -m onnx2tf.
    Do NOT use .resolve() on sys.executable — it follows the Python symlink to
    Homebrew, losing the venv bin directory.
    """
    # 1) Preferred: binary installed in the same venv as the running Python.
    venv_cli = Path(sys.executable).parent / "onnx2tf"
    if venv_cli.exists():
        return [str(venv_cli)]

    # 2) PATH fallback.
    cli = shutil.which("onnx2tf")
    if cli:
        return [cli]

    # 3) Module fallback.
    try:
        import onnx2tf  # noqa: F401

        return [sys.executable, "-m", "onnx2tf"]
    except Exception as exc:
        raise RuntimeError(
            "Impossible de trouver onnx2tf. Installe-le dans le meme environnement "
            "Python que celui qui execute ce script: pip install onnx2tf"
        ) from exc


def export_onnx(state_dict_path: Path, onnx_path: Path, opset: int) -> None:
    """Load PyTorch model and export it to ONNX."""
    model = SimpleMATR1CNN(in_channels=1, channels=16, input_height=100, input_width=1000)
    state_dict = torch.load(state_dict_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    # We export with 4D input (N, C, H, W) to match MCU inference shape.
    dummy = torch.randn(1, 1, 100, 1000, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch"},
            "output": {0: "batch"},
        },
    )


def convert_onnx_to_saved_model(onnx_path: Path, saved_model_dir: Path) -> None:
    """Deprecated helper kept for compatibility (not used)."""
    onnx2tf_cmd = get_onnx2tf_command()
    if saved_model_dir.exists():
        shutil.rmtree(saved_model_dir)

    run_cmd(onnx2tf_cmd + ["-i", str(onnx_path), "-o", str(saved_model_dir)])


def build_calibration_file(x_train: np.ndarray, repr_samples: int, out_path: Path) -> None:
    """Build NHWC float32 calibration tensor for onnx2tf -oiqt.

    Les features brutes sont passées telles quelles (même distribution que
    pendant l'entraînement PyTorch). onnx2tf déterminera ainsi les bons scales
    de quantification pour la plage réelle des activations.
    """
    n = min(repr_samples, len(x_train))
    x = x_train[:n].astype(np.float32)

    # N,H,W -> N,H,W,C=1 (format NHWC attendu par onnx2tf)
    x = np.expand_dims(x, axis=-1)

    np.save(out_path, x)


def get_first_onnx_input_name(onnx_path: Path) -> str:
    """Read ONNX input name to pass to onnx2tf -cind."""
    import onnx

    model = onnx.load(str(onnx_path))
    if not model.graph.input:
        raise RuntimeError(f"No ONNX inputs found in {onnx_path}")
    return model.graph.input[0].name


def convert_onnx_to_tflite_int8(
    onnx_path: Path,
    output_dir: Path,
    x_train: np.ndarray,
    repr_samples: int,
) -> Path:
    """Convert ONNX directly to INT8 TFLite using onnx2tf quantization path."""
    onnx2tf_cmd = get_onnx2tf_command()

    output_dir.mkdir(parents=True, exist_ok=True)

    # Clean previous onnx2tf artifacts but keep the ONNX source file.
    for old in output_dir.glob("*.tflite"):
        old.unlink(missing_ok=True)
    for old in output_dir.glob("*tensor_correspondence_report.json"):
        old.unlink(missing_ok=True)
    for old in output_dir.glob("schema*"):
        old.unlink(missing_ok=True)

    calib_path = output_dir / "calib_input.npy"
    build_calibration_file(x_train=x_train, repr_samples=repr_samples, out_path=calib_path)

    input_name = get_first_onnx_input_name(onnx_path)

    # mean=0, std=1 : les données de calibration sont brutes (aucune normalisation
    # supplémentaire appliquée par onnx2tf). Les scales seront déterminés à partir
    # de la plage réelle des features d'entraînement.
    run_cmd(
        onnx2tf_cmd
        + [
            "-i",
            str(onnx_path),
            "-o",
            str(output_dir),
            "-oiqt",
            "-iqd",
            "int8",
            "-oqd",
            "int8",
            "-nof16",
            "-cind",
            input_name,
            str(calib_path),
            "[[[[0.0]]]]",
            "[[[[1.0]]]]",
        ]
    )

    candidates = sorted(output_dir.glob("*.tflite"), key=lambda p: os.path.getmtime(p), reverse=True)
    if not candidates:
        raise RuntimeError(f"No .tflite generated in {output_dir}")

    # Prefer integer/full-integer variants when several files exist.
    for c in candidates:
        name = c.name.lower()
        if "integer_quant" in name or "full_integer" in name or "int8" in name:
            return c
    return candidates[0]


def extract_tflite_quant_metadata(tflite_path: Path, out_json_path: Path) -> None:
    """Dump input/output tensor quantization metadata to JSON."""
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    in_scale, in_zero = input_details["quantization"]
    out_scale, out_zero = output_details["quantization"]

    meta = {
        "input": {
            "name": input_details["name"],
            "shape": [int(v) for v in input_details["shape"]],
            "dtype": str(input_details["dtype"]),
            "scale": float(in_scale),
            "zero_point": int(in_zero),
        },
        "output": {
            "name": output_details["name"],
            "shape": [int(v) for v in output_details["shape"]],
            "dtype": str(output_details["dtype"]),
            "scale": float(out_scale),
            "zero_point": int(out_zero),
        },
        "label_transform": {
            "mean_log": 6.433353424072266,
            "std_log": 0.3766595721244812,
            "inverse_formula": "rul = exp((y_int8 - zp_out) * scale_out * std_log + mean_log)",
        },
    }

    out_json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert MATR1 CNN to TFLite INT8 for Arduino")
    parser.add_argument("--opset", type=int, default=18, help="ONNX opset version")
    parser.add_argument(
        "--repr-samples",
        type=int,
        default=24,
        help="Number of samples from X_train for INT8 calibration",
    )
    args = parser.parse_args()

    model_dir = PROJECT_ROOT / "model"
    data_dir = PROJECT_ROOT / "data"
    out_dir = PROJECT_ROOT / "model" / "arduino"
    out_dir.mkdir(parents=True, exist_ok=True)

    state_dict_path = model_dir / "matr1_cnn_state_dict.pt"
    if not state_dict_path.exists():
        raise FileNotFoundError(f"Missing model checkpoint: {state_dict_path}")

    x_train_path = data_dir / "X_train.npy"
    if not x_train_path.exists():
        raise FileNotFoundError(f"Missing calibration data: {x_train_path}")

    x_train = np.load(x_train_path).astype(np.float32)
    if x_train.ndim != 3 or x_train.shape[1:] != (100, 1000):
        raise ValueError(f"Unexpected X_train shape: {x_train.shape}, expected (N, 100, 1000)")

    onnx_path = out_dir / "matr1_cnn.onnx"
    tflite_path = out_dir / "matr1_cnn_int8.tflite"
    meta_path = out_dir / "matr1_cnn_int8_metadata.json"

    print("[1/4] Export ONNX")
    export_onnx(state_dict_path, onnx_path, opset=args.opset)
    print(f"  ✓ {onnx_path}")

    print("[2/4] ONNX -> TFLite INT8 (onnx2tf)")
    generated_tflite = convert_onnx_to_tflite_int8(
        onnx_path=onnx_path,
        output_dir=out_dir,
        x_train=x_train,
        repr_samples=args.repr_samples,
    )
    if generated_tflite.resolve() != tflite_path.resolve():
        shutil.copyfile(generated_tflite, tflite_path)
    print(f"  ✓ {tflite_path}")

    print("[3/4] Extract quantization metadata")
    extract_tflite_quant_metadata(tflite_path, meta_path)
    print(f"  ✓ {meta_path}")

    print("\nConversion terminee.")
    print("Fichier principal Arduino: model/arduino/matr1_cnn_int8.tflite")
    print("Étape suivante: xxd -i model/arduino/matr1_cnn_int8.tflite > model/arduino/model_data.h")


if __name__ == "__main__":
    main()
