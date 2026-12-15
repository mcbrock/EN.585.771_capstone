'''
Script Purpose: The script that creates the pre-trained CNN model the app uses
Author: Mayalen Brock
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix

import os
from pathlib import Path
import wfdb
import numpy as np

from models.preprocess_beats import get_heartbeats
from data.data_loader import download_dataset

# neural network class
class Net(nn.Module):
    def __init__(self):
        super().__init__()

        # use 1D instead of 2D because ECG is 1D, not like images
        self.conv1 = nn.Conv1d(1, 6, 5) # 1 input channel. output = 284 = 288-5+1
        self.pool = nn.MaxPool1d(2, 2) # output = 142 = 284/2 
        self.conv2 = nn.Conv1d(6, 16, 5) # output = 138 = 142-5+1
        self.fc1 = nn.Linear(16 * 69, 64) # output = 69 = 138/2
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1) # flatten all dimensions except batch
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return x

# combines heartbeats and classifications from recordings
def combine_heartbeats(recordings, recording_data):

    x = []
    y = []

    for recording in recordings:

        beats = recording_data[recording]["x"]
        classifications = recording_data[recording]["y"]

        # get each heartbeat and classification in the recording
        for i in range(len(beats)):
            x.append(beats[i])
            y.append(classifications[i])

    # convert to np arrays
    x = np.array(x)
    y = np.array(y)

    return x, y

# normalize inputs and split up training and test data
def normalize_and_split(recording_data):

    # get list of valid recordings
    recordings = np.array(sorted(recording_data.keys()))

    n = len(recordings)

    # split data 70 (train), 30 (test)
    trainFraction = 0.70

    # make split reproducible
    np.random.seed(10)

    # randomly select training recordings
    sample = np.random.uniform(size=n) < trainFraction

    # recordings 201 and 202 are from the same patient:
    # https://physionet.org/content/mitdb/1.0.0/
    # So, keep recordings from the same patient together
    if "201" in recordings and "202" in recordings:
        sample[recordings == "202"] = sample[recordings == "201"]

    # split training from other recordings
    train_recordings = recordings[sample]
    test_recordings = recordings[~sample]


    print("Training recordings:", train_recordings)
    print("Testing recordings:", test_recordings)

    # combine heartbeats for both splits 
    x_train, y_train = combine_heartbeats(train_recordings, recording_data)
    x_test, y_test = combine_heartbeats(test_recordings, recording_data)

    # make sure that both splits have both classification labels
    if len(np.unique(y_train)) != 2:
        raise ValueError("Training data must contain both classes.")

    if len(np.unique(y_test)) != 2:
        raise ValueError("Testing data must contain both classes.")


    ### Normalize the measurements 

    # calculate normalization values using training data
    train_mean = np.mean(x_train)
    train_std = np.std(x_train)

    if train_std == 0:
        raise ValueError("Training standard deviation is zero.")

    # normalize splits using training stats
    x_train = (x_train - train_mean) / train_std
    x_test = (x_test - train_mean) / train_std

    ### Reshape for training

    num_channels = 1
    num_samples = x_train.shape[1]

    # reshape x inputs 
    x_train = x_train.reshape(len(x_train), num_channels, num_samples)
    x_test = x_test.reshape(len(x_test), num_channels, num_samples)

    # reshape y classifications
    y_train = y_train.reshape(len(y_train), 1)
    y_test = y_test.reshape(len(y_test), 1)


    # print class distributions
    print("\nTraining normal beats:", np.sum(y_train == 0))
    print("Training non-normal beats:", np.sum(y_train == 1))

    print("\nTesting normal beats:", np.sum(y_test == 0))
    print("Testing non-normal beats:", np.sum(y_test == 1))


    return (
        x_train, y_train,
        x_test, y_test,
        train_mean, train_std,
        train_recordings, test_recordings
    )

# trains a model using 1D neural network that classifies non normal and normal ECG recordings
def train_model():

    # get data path
    data_folder = download_dataset()

    # find all recordings
    recordings_all = []

    for file in os.listdir(data_folder):
        name, extension = os.path.splitext(file)

        # only add recordings if it has all of the required file formats
        if (extension == ".hea" and os.path.exists(data_folder / (name + ".dat")) and os.path.exists(data_folder / (name + ".atr"))):
            recordings_all.append(name)

    # put the records in numerical order
    recordings_all.sort()

    # heartbeats and their classifications (per patient)
    recording_data = {}

    for recording in recordings_all:

        print(f"Processing recording {recording}")

        # Get selected patient's ECG recording
        patient_record = wfdb.rdrecord(str(data_folder / recording))

        # Load annotations for patient and their descriptions
        patient_annotations = wfdb.rdann(str(data_folder / recording), "atr", return_label_elements=["symbol", "description"])

        # Extract individual heartbeats
        x, y, beat_samples = get_heartbeats(
            patient_record,
            patient_annotations
        )

        # add eligable heartbeat recordings
        if len(x) > 0:
            recording_data[recording] = {"x": x, "y": y}

    print("Total eligible recordings:", len(recording_data))

    (x_train, y_train, x_test, y_test, train_mean, train_std, train_recordings, test_recordings
     ) = normalize_and_split(recording_data)

    # make sure theres no overlap
    print("Training/testing overlap:", set(train_recordings) & set(test_recordings))

    net = Net()

    # Make neural network initialization reproducible
    model_seed = 34
    torch.manual_seed(model_seed)

    # loss function and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(net.parameters(), lr=0.001)

    # creates the tensor datasets
    trainDataset = TensorDataset(torch.Tensor(x_train), torch.Tensor(y_train))
    testDataset = TensorDataset(torch.Tensor(x_test), torch.Tensor(y_test))

    # make dataloaders
    trainloader = torch.utils.data.DataLoader(trainDataset, batch_size=100, shuffle=True, num_workers=0)
    testloader = torch.utils.data.DataLoader(testDataset, batch_size=100, shuffle=False, num_workers=0)

    ### Training

    epochs = 10
    training_losses = []

    print("\nStarting Training...")
    print(f"Number of training heartbeats: {len(trainDataset)}")
    print(f"Number of training batches: {len(trainloader)}")

    # Train neural network
    for epoch in range(epochs):

        net.train()

        running_loss = 0.0

        for i, data in enumerate(trainloader, 0):

            # get inputs and labels
            inputs, labels = data

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            outputs = net(inputs)

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # store loss
            running_loss += loss.item() * len(inputs)

        # average loss per heartbeat
        training_loss = running_loss / len(trainDataset)

        training_losses.append(training_loss)

        print(f"Epoch {epoch + 1}: Average Loss = {training_loss:.4f}")

    print("Finished Training")

    # create folder for trained model
    model_folder = Path(__file__).resolve().parent / "models"
    model_folder.mkdir(exist_ok=True)

    # save model and preprocessing information
    torch.save(
        {
            "model_state": net.state_dict(),
            "train_mean": float(train_mean),
            "train_std": float(train_std),
            "train_recordings": train_recordings.tolist(),
            "test_recordings": test_recordings.tolist(),
            "training_losses": training_losses
        },
        model_folder / f"ecg_model.pth"
    )

    print("Model saved successfully.")

    ### Testing

    # Set neural network to evaluation mode
    net.eval()

    actual_labels = []
    predicted_labels = []

    with torch.no_grad():

        for i, data in enumerate(testloader, 0):

            # Get inputs and labels
            inputs, labels = data

            # Make predictions
            outputs = net(inputs)

            # Classify each heartbeat
            predictions = (outputs >= 0.5).int()

            # store the actual and predicted classifications
            for j in range(len(labels)):

                actual_labels.append(labels[j].item())
                predicted_labels.append(predictions[j].item())

    print("Finished Testing")

    # convert classifications into np arrays
    actual_labels = np.array(actual_labels)
    predicted_labels = np.array(predicted_labels)

    # count correct predictions
    correct_predictions = np.sum(actual_labels == predicted_labels)

    # calculate accuracy
    accuracy = correct_predictions / len(actual_labels)

    print("Total predictions:", len(actual_labels))
    print("Correct predictions:", correct_predictions)
    print(f"Accuracy: {round(accuracy * 100, 2)}%")

    # calculate performance metrics
    precision = precision_score(actual_labels, predicted_labels, zero_division=0)
    recall = recall_score(actual_labels, predicted_labels, zero_division=0)
    f1 = f1_score(actual_labels, predicted_labels, zero_division=0)

    print(f"Accuracy: {round(accuracy * 100, 2)}%")
    print(f"Precision: {round(precision * 100, 2)}%")
    print(f"Recall: {round(recall * 100, 2)}%")
    print(f"F1 Score: {round(f1, 4)}")

    # calculate confusion matrix
    matrix = confusion_matrix(actual_labels, predicted_labels, labels=[0, 1])

    print("Confusion Matrix:")
    print(matrix)

if __name__ == "__main__":
    train_model()