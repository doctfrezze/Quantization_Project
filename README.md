# MATR1 CNN Model

This repository contains a Convolutional Neural Network (CNN) model trained on the MATR1 dataset for predicting cell properties. The model is optimized for deployment on resource-constrained devices, including quantized versions for TensorFlow Lite and Arduino.

## Model Overview

- **Architecture**: CNN
- **Input Shape**: (100, 1000) - representing cell feature data
- **Trainable Parameters**: 36,817
- **Dataset**: MATR1 (primary split)
- **Training Cells**: 41
- **Test Cells**: 42
- **Best Test RMSE**: 86.6837

## Project Structure

### Data (`data/`)
- `X_train.npy`, `y_train.npy`: Training data and labels
- `X_test.npy`, `y_test.npy`: Test data and labels
- `train_cell_ids.csv`, `test_cell_ids.csv`: Cell identifiers
- `metadata.json`: Dataset metadata (shapes, dtypes)
- `label_transform.json`: Label transformation details

### Model (`model/`)
- `matr1_cnn_state_dict.pt`: PyTorch model state dictionary
- `matr1_cnn_dynamic_quantized.pt`: Dynamically quantized PyTorch model
- `matr1_cnn_static_quantized.pt`: Statically quantized PyTorch model
- `matr1_cnn_static_quantized_scripted.pt`: Scripted quantized model
- `metadata.json`: Model metadata
- `test_predictions_from_pkl.csv`: Test predictions


### Quantized Models (`f16/`)
- Various TensorFlow Lite models with different quantization schemes:
  - Float16, Float32, INT8, INT16 activations
- `schema.fbs`, `schema_generated.py`: FlatBuffers schema for TFLite

### Pruning (`pruning/`)
- `matr1_cnn_pruned.pt`: Pruned model
- `matr1_cnn_unstructured_pruned.pt`: Unstructured pruned model
- `pruning.py`, `unstructured_pruning.py`: Pruning scripts

### Quantization (`quantization/`)
- Scripts for converting models to TFLite with various quantization methods
- `convert_to_tflite_float32.py`: Float32 conversion
- `convert_to_tflite_int8.py`: INT8 conversion
- `Dynamic_quantization.py`: Dynamic quantization
- `Static_quantization.py`: Static quantization
- `generate_model_header.py`: Generate C header for model
- `generate_sample_header.py`: Generate C header for sample data

### Scripts (`scripts/`)
- `data_vis.py`: Data visualization
- `export_cnn.py`: Export CNN model
- `load_cnn.py`: Load and use the model
- `test_tflite_int8.py`: Test INT8 TFLite model

### Visualizations (`visualizations/`)
- Directory for generated visualizations


## Installation

1. Clone or download this repository.
2. Install required Python packages:
   ```bash
   pip install torch torchvision torchaudio
   pip install tensorflow
   pip install numpy pandas matplotlib
   ```

## Usage

### Loading the PyTorch Model

```python
import torch
from scripts.load_cnn import load_model

model = load_model('model/matr1_cnn_state_dict.pt')
model.eval()
```

### Running Inference

```python
import numpy as np

# Load test data
X_test = np.load('data/X_test.npy')

# Assuming model is loaded
with torch.no_grad():
    predictions = model(torch.tensor(X_test, dtype=torch.float32))
```

### Using Quantized Models

For TensorFlow Lite models, use the scripts in `quantization/` or `scripts/test_tflite_int8.py`.

## Training and Evaluation

The model was trained on the MATR1 dataset. For training details, refer to the original training scripts (not included in this archive).

Evaluation metrics:
- RMSE on test set: 86.6837

## Contributing

This is an archived model package. For modifications or improvements, please contact the maintainers.

## License

[Specify license if applicable]
