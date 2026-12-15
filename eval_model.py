# Author: Mayalen Brock

import torch
import wfdb
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import TensorDataset

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from models.train_model import Net
from models.preprocess_beats import get_heartbeats
from data.data_loader import download_dataset


# Load saved model
model_path = Path(__file__).resolve().parent / "models" / "ecg_model_10_epochs_seed_30.pth"

saved_model = torch.load(
    model_path,
    map_location="cpu",
    weights_only=True
)

net = Net()
net.load_state_dict(saved_model["model_state"])
net.eval()

# Get saved normalization statistics and testing recordings
train_mean = saved_model["train_mean"]
train_std = saved_model["train_std"]
test_recordings = saved_model["test_recordings"]

data_folder = download_dataset()

actual_labels = []
predicted_labels = []

# Evaluate each testing recording
with torch.no_grad():

    for recording in test_recordings:

        # Load recording and annotations
        patient_record = wfdb.rdrecord(
            str(data_folder / recording)
        )

        patient_annotations = wfdb.rdann(
            str(data_folder / recording),
            "atr",
            return_label_elements=["symbol", "description"]
        )

        # Extract heartbeats
        x, y, beat_samples = get_heartbeats(
            patient_record,
            patient_annotations
        )

        if len(x) == 0:
            continue

        # Normalize using training statistics
        x = (x - train_mean) / train_std

        # Reshape inputs and labels
        x = x.reshape(len(x), 1, 288)
        y = y.reshape(len(y), 1)

        # Create testing dataset and DataLoader
        testDataset = TensorDataset(
            torch.Tensor(x),
            torch.Tensor(y)
        )

        testloader = torch.utils.data.DataLoader(
            testDataset,
            batch_size=100,
            shuffle=False
        )

        # Generate predictions
        for inputs, labels in testloader:

            outputs = net(inputs)

            predictions = (outputs >= 0.5).int()

            for j in range(len(labels)):

                actual_labels.append(labels[j].item())
                predicted_labels.append(predictions[j].item())


# Calculate performance metrics
accuracy = accuracy_score(actual_labels, predicted_labels)

precision = precision_score(
    actual_labels, predicted_labels, zero_division=0
)

recall = recall_score(
    actual_labels, predicted_labels, zero_division=0
)

f1 = f1_score(
    actual_labels, predicted_labels, zero_division=0
)

matrix = confusion_matrix(
    actual_labels, predicted_labels, labels=[0, 1]
)

# Print results
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall: {recall * 100:.2f}%")
print(f"F1 Score: {f1:.4f}")

print("\nConfusion Matrix:")
print(matrix)

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["Normal", "Non-normal"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("CNN Confusion Matrix")
plt.tight_layout()
plt.show()