"""
Test du modèle TFLite INT8 (matr1_cnn_int8.tflite) sur les données de test.

Pipeline d'inférence :
1. Normalisation de l'entrée [0, 1] avec le min/max global de X_train
   (identique à la calibration onnx2tf)
2. Quantification float -> int16 (scale = 1/32768, zero_point = 0)
3. Inférence TFLite
4. Déquantification int16 -> float
5. Transformation inverse : RUL = exp(y * std_log + mean_log)

Métriques reportées : MAE, RMSE, R², MAPE
Comparaison avec les prédictions PyTorch (model/test_predictions_from_pkl.csv)

Usage :
    python scripts/test_tflite_int8.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Auto-restart avec le venv TF si tensorflow est absent (Python 3.14 / .venv)
# ---------------------------------------------------------------------------
try:
    import tensorflow  # noqa: F401
except ModuleNotFoundError:
    _root = Path(__file__).resolve().parent.parent
    _tf_python = _root / ".venv-tf" / "bin" / "python"
    if _tf_python.exists():
        print(
            f"[auto-restart] tensorflow absent de {sys.executable!r}, "
            f"relance avec {_tf_python}"
        )
        raise SystemExit(subprocess.call([str(_tf_python)] + sys.argv))
    raise RuntimeError(
        "tensorflow introuvable. Installe-le dans un venv Python 3.12 :\n"
        "  python3.12 -m venv .venv-tf && source .venv-tf/bin/activate\n"
        "  pip install tensorflow numpy pandas"
    )

import json
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
TFLITE_PATH   = PROJECT_ROOT / "model" / "arduino" / "matr1_cnn_int8.tflite"
META_PATH     = PROJECT_ROOT / "model" / "arduino" / "matr1_cnn_int8_metadata.json"
LABEL_TR_PATH = PROJECT_ROOT / "data" / "label_transform.json"
X_TRAIN_PATH  = PROJECT_ROOT / "data" / "X_train.npy"
X_TEST_PATH   = PROJECT_ROOT / "data" / "X_test.npy"
Y_TEST_PATH   = PROJECT_ROOT / "data" / "y_test.npy"
CELL_IDS_PATH = PROJECT_ROOT / "data" / "test_cell_ids.csv"
PYTORCH_PREDS = PROJECT_ROOT / "model" / "test_predictions_from_pkl.csv"
OUT_CSV       = PROJECT_ROOT / "model" / "arduino" / "test_predictions_tflite_int8.csv"


# ---------------------------------------------------------------------------
# Chargement des données
# ---------------------------------------------------------------------------
def load_data():
    x_train = np.load(X_TRAIN_PATH).astype(np.float32)
    x_test  = np.load(X_TEST_PATH).astype(np.float32)
    y_test  = np.load(Y_TEST_PATH).astype(np.float32)

    # Lecture des cell_ids (première colonne, première ligne = header)
    cell_ids = pd.read_csv(CELL_IDS_PATH, header=None).iloc[1:, 0].tolist()

    with open(LABEL_TR_PATH) as f:
        label_tr = json.load(f)

    return x_train, x_test, y_test, cell_ids, label_tr


# ---------------------------------------------------------------------------
# Préprocessing identique à la calibration onnx2tf
# ---------------------------------------------------------------------------
def normalize_input(x: np.ndarray, x_min: float, x_max: float) -> np.ndarray:
    """Normalise dans [0, 1] avec le min/max global de X_train."""
    if x_max > x_min:
        return (x - x_min) / (x_max - x_min)
    return np.zeros_like(x, dtype=np.float32)


def quantize_to_int16(x_norm: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """float32 -> int16 selon scale/zero_point du modèle TFLite."""
    x_q = np.round(x_norm / scale) + zero_point
    return x_q.clip(-32768, 32767).astype(np.int16)


# ---------------------------------------------------------------------------
# Transformation inverse des labels
# ---------------------------------------------------------------------------
def inverse_label_transform(y_float: float, mean_log: float, std_log: float) -> float:
    """Dénormalise la sortie du modèle en RUL (cycles)."""
    return float(np.exp(y_float * std_log + mean_log))


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    errors = y_pred - y_true
    abs_errors = np.abs(errors)
    mae  = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mape = float(np.mean(abs_errors / np.maximum(np.abs(y_true), 1e-8)) * 100)
    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"MAE": mae, "RMSE": rmse, "MAPE_%": mape, "R2": r2}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    # --- Chargement ---
    print("Chargement des données...")
    x_train, x_test, y_test, cell_ids, label_tr = load_data()

    mean_log = label_tr["mean_log"]
    std_log  = label_tr["std_log"]

    # Normalisation globale (min/max du train, comme lors de la calibration)
    x_min = float(np.min(x_train))
    x_max = float(np.max(x_train))
    print(f"  X_train min={x_min:.4f}  max={x_max:.4f}  (utilisé pour la normalisation)")

    # --- Modèle TFLite ---
    interpreter = tf.lite.Interpreter(model_path=str(TFLITE_PATH))
    interpreter.allocate_tensors()

    inp_details = interpreter.get_input_details()[0]
    out_details = interpreter.get_output_details()[0]

    inp_scale, inp_zp = inp_details["quantization"]
    out_scale, out_zp = out_details["quantization"]
    inp_dtype = inp_details["dtype"]
    out_dtype = out_details["dtype"]

    print(f"  Modèle : {TFLITE_PATH.name}")
    print(f"  Entrée : dtype={inp_dtype.__name__}  scale={inp_scale:.2e}  zp={inp_zp}")
    print(f"  Sortie : dtype={out_dtype.__name__}  scale={out_scale:.2e}  zp={out_zp}")

    # --- Inférence ---
    print(f"\nInférence sur {len(x_test)} échantillons de test...")
    y_pred_rul = []

    for i, x_sample in enumerate(x_test):
        # 1. Normalisation [0, 1]
        x_norm = normalize_input(x_sample, x_min, x_max)

        # 2. Mise en forme NHWC (1, H, W, C)
        x_nhwc = x_norm[np.newaxis, :, :, np.newaxis]  # (1, 100, 1000, 1)

        # 3. Quantification vers le dtype du modèle
        if inp_dtype == np.int8:
            x_q = np.round(x_nhwc / inp_scale).astype(np.int8) + inp_zp
            x_q = x_q.clip(-128, 127).astype(np.int8)
        else:  # int16
            x_q = quantize_to_int16(x_nhwc, inp_scale, inp_zp)

        # 4. Inférence
        interpreter.set_tensor(inp_details["index"], x_q)
        interpreter.invoke()
        y_q = interpreter.get_tensor(out_details["index"])[0]  # scalaire quantifié

        # 5. Déquantification -> valeur normalisée
        y_float = float((int(y_q) - out_zp) * out_scale)

        # 6. Transformation inverse log-zscore -> RUL
        rul = inverse_label_transform(y_float, mean_log, std_log)
        y_pred_rul.append(rul)

        if (i + 1) % 10 == 0 or i == 0:
            print(f"  [{i+1:2d}/{len(x_test)}]  {cell_ids[i]:18s}  "
                  f"y_true={y_test[i]:.1f}  y_pred={rul:.1f}  "
                  f"err={abs(rul - y_test[i]):.1f}")

    y_pred_arr = np.array(y_pred_rul, dtype=np.float32)

    # --- Métriques INT8 ---
    metrics = compute_metrics(y_test, y_pred_arr)
    print("\n" + "=" * 55)
    print("Métriques TFLite INT8 sur le jeu de test")
    print("=" * 55)
    for k, v in metrics.items():
        print(f"  {k:<12} {v:.4f}")

    # --- Comparaison avec PyTorch ---
    if PYTORCH_PREDS.exists():
        df_pt = pd.read_csv(PYTORCH_PREDS)
        if "y_pred" in df_pt.columns and "y_true" in df_pt.columns:
            pt_metrics = compute_metrics(
                df_pt["y_true"].values.astype(np.float32),
                df_pt["y_pred"].values.astype(np.float32),
            )
            print("\nMétriques PyTorch float32 (référence)")
            print("=" * 55)
            for k, v in pt_metrics.items():
                print(f"  {k:<12} {v:.4f}")

            print("\nDégradation INT8 vs PyTorch")
            print("=" * 55)
            for k in metrics:
                diff = metrics[k] - pt_metrics[k]
                sign = "+" if diff >= 0 else ""
                print(f"  {k:<12} {sign}{diff:.4f}")

    # --- Sauvegarde CSV ---
    df_out = pd.DataFrame({
        "cell_id":   cell_ids,
        "y_true":    y_test,
        "y_pred":    y_pred_arr,
        "abs_error": np.abs(y_pred_arr - y_test),
    })
    df_out.to_csv(OUT_CSV, index=False)
    print(f"\nRésultats sauvegardés : {OUT_CSV}")


if __name__ == "__main__":
    main()
