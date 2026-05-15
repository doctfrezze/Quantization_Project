"""
Convert SimpleMATR1CNN (PyTorch state_dict) to float32 TensorFlow Lite.

Pipeline:
1) Load PyTorch state_dict
2) Export to ONNX
3) Convert ONNX -> TFLite float32 via onnx2tf (no quantization)
4) Save .tflite next to the INT8 model in model/arduino/

Usage:
    python quantization/convert_to_tflite_float32.py

Optional:
    python quantization/convert_to_tflite_float32.py --opset 13

Dependencies:
    pip install torch numpy onnx onnx2tf
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Auto-restart with the TF-capable venv if tensorflow is not available.
# onnx2tf requires TensorFlow; Python 3.14 does not support it, so we
# delegate to .venv-tf (Python 3.12) when present.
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


# ---------------------------------------------------------------------------
# Model architecture (must match the saved state_dict)
# ---------------------------------------------------------------------------

class ConvModule(nn.Module):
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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
    This avoids picking up an onnx2tf from a different venv that lacks tensorflow.
    """
    # 1) Preferred: binary installed in the same venv as the running Python.
    # Do NOT use .resolve() here — it follows the Python symlink to Homebrew,
    # losing the venv bin directory.
    venv_cli = Path(sys.executable).parent / "onnx2tf"
    if venv_cli.exists():
        return [str(venv_cli)]

    # 2) PATH fallback (less reliable when multiple venvs are activated).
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


# ---------------------------------------------------------------------------
# Conversion steps
# ---------------------------------------------------------------------------

def export_onnx(state_dict_path: Path, onnx_path: Path, opset: int) -> None:
    """Load PyTorch state_dict and export to ONNX (float32, batch-dynamic)."""
    model = SimpleMATR1CNN(in_channels=1, channels=16, input_height=100, input_width=1000)
    state_dict = torch.load(state_dict_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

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


def convert_onnx_to_tflite_float32(onnx_path: Path, output_dir: Path) -> Path:
    """Convert ONNX to TFLite float32 using onnx2tf (no quantization)."""
    onnx2tf_cmd = get_onnx2tf_command()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale artifacts.
    for old in output_dir.glob("*.tflite"):
        old.unlink(missing_ok=True)

    # --output_no_quant_float16: ne pas générer le fichier float16 automatique
    run_cmd(onnx2tf_cmd + ["-i", str(onnx_path), "-o", str(output_dir), "-nof16"])

    # Supprimer les éventuels résidus float16 si le flag n'est pas supporté.
    for f16 in output_dir.glob("*float16*.tflite"):
        f16.unlink(missing_ok=True)

    candidates = sorted(
        output_dir.glob("*.tflite"),
        key=lambda p: os.path.getmtime(p),
        reverse=True,
    )
    if not candidates:
        raise RuntimeError(f"Aucun fichier .tflite genere dans {output_dir}")

    return candidates[0]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert MATR1 CNN state_dict (PyTorch) to TFLite float32"
    )
    parser.add_argument("--opset", type=int, default=18, help="Version opset ONNX (defaut: 18)")
    args = parser.parse_args()

    model_dir = PROJECT_ROOT / "model"
    out_dir = PROJECT_ROOT / "model" / "arduino"
    out_dir.mkdir(parents=True, exist_ok=True)

    state_dict_path = model_dir / "matr1_cnn_state_dict.pt"
    if not state_dict_path.exists():
        raise FileNotFoundError(f"Checkpoint introuvable: {state_dict_path}")

    onnx_path = out_dir / "matr1_cnn.onnx"
    tflite_dest = out_dir / "matr1_cnn_float32.tflite"

    print("[1/2] Export PyTorch -> ONNX")
    export_onnx(state_dict_path, onnx_path, opset=args.opset)
    print(f"  OK  {onnx_path}")

    print("[2/2] ONNX -> TFLite float32 (onnx2tf)")
    generated = convert_onnx_to_tflite_float32(onnx_path=onnx_path, output_dir=out_dir)
    if generated.resolve() != tflite_dest.resolve():
        shutil.copyfile(generated, tflite_dest)
    print(f"  OK  {tflite_dest}")

    size_kb = tflite_dest.stat().st_size / 1024
    print(f"\nConversion terminee. Taille: {size_kb:.1f} Ko")
    print(f"Modele: {tflite_dest}")


if __name__ == "__main__":
    main()
