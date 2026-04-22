from pathlib import Path

import joblib
import numpy as np
from scipy.interpolate import interp1d
import torch
from torch import nn

INPUT_SIZE = 200
NUM_CLASSES = 13
PROJ_ROOT = Path(__file__).resolve().parents[0]
MODELS_DIR = PROJ_ROOT / "ML_models"
SVM_MODEL = MODELS_DIR / "svm_model.pkl"
CNN_MODEL = MODELS_DIR / "cnn_model.pkl"
STD_SCALER = MODELS_DIR / "std_scaler.pkl"


class DynamogramCNN(nn.Module):
    def __init__(self, input_size=INPUT_SIZE, num_classes=NUM_CLASSES):
        super(DynamogramCNN, self).__init__()

        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.dropout1 = nn.Dropout(0.3)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(2)
        self.dropout2 = nn.Dropout(0.3)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.pool3 = nn.MaxPool1d(2)
        self.dropout3 = nn.Dropout(0.3)

        self.fc1 = nn.Linear(128 * 25, 256)
        self.relu = nn.ReLU()
        self.fc_dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.dropout1(self.pool1(self.bn1(self.relu(self.conv1(x)))))
        x = self.dropout2(self.pool2(self.bn2(self.relu(self.conv2(x)))))
        x = self.dropout3(self.pool3(self.bn3(self.relu(self.conv3(x)))))

        x = x.view(x.size(0), -1)
        x = self.fc_dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


def _parse_csv_file(file_bytes: bytes) -> np.ndarray:
    array = np.fromstring(file_bytes, dtype=float, sep=",")
    if len(array) == INPUT_SIZE:
        return array.reshape(1, -1)
    return _interpolate_to_200(array).reshape(1, -1)


def _interpolate_to_200(
    load: np.ndarray[float],
    n_points: int = 200,
) -> np.ndarray[float]:
    """Интерполирует нагрузки динамограммы к 200 значениям.

    :param np.ndarray[float] load: одномерный массив numpy из нагрузок
    :param int n_points: количество точек после интерполяции, defaults to 200
    """
    load = np.asarray(load, dtype=float)
    n_original = len(load)

    # Создаём исходную ось X
    x_original = np.arange(n_original)

    # Создаём целевую ось X
    x_new = np.linspace(0, n_original - 1, n_points)

    # Интерполяция
    f = interp1d(x_original, load, kind="cubic",
                 fill_value="extrapolate", bounds_error=False)

    return f(x_new)

def run_inference(model_id: str, file_bytes: bytes) -> np.ndarray:
    signal = _parse_csv_file(file_bytes)
    std_scaler = joblib.load(STD_SCALER)
    signal = std_scaler.transform(signal)
    match model_id:
        case "svm":
            model = joblib.load(SVM_MODEL)
            return model.predict_proba(signal)
        case "cnn":
            model_state = joblib.load(CNN_MODEL)
            model = DynamogramCNN(input_size=INPUT_SIZE, num_classes=NUM_CLASSES)
            model.load_state_dict(model_state)
            model.eval()
            x_tensor = torch.FloatTensor(signal).unsqueeze(1)
            with torch.no_grad():
                outputs = model(x_tensor)
                return torch.softmax(outputs, dim=1).cpu().numpy()
        case _:
            err_msg = f"Модель '{model_id}' не поддерживается."
            raise ValueError(err_msg)

