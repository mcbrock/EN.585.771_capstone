# Capstone Project: ECG Analysis and Arrhythmia Prediction

**Author:** Mayalen Brock  
**Course:** EN.585.771 Biomedical Data Science

## Overview
This project consists of a Streamlit application that explores electrocardiogram (ECG) recordings, __, and includes a one dimensional convolutional neural network (CNN) that classifies individual heartbeats as normal or non normal. To do this, signal pre-processing, supervised learning, and data visualization was used. 

The data base used in the application and throughout this project is the MIT-BIH Arrhythmia Database. 

## Dataset

The [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) contains 48 approximately half-hour, two-channel ECG recordings from 47 subjects, sampled at 360 Hz. WFDB reads the signal (`.dat`), header (`.hea`) and annotation (`.atr`) files. The application downloads the dataset when needed and reuses local files when available.

One important note is that recordings 201 and 202 are from the same patient.

## Features of the App

The app contains three tabs that the user can navigate. Each tab has a different purpose and way to interact with the arrhythmia database. Below is a table of each tab and its purpose. 

Each "recording" corresponds to a different patient's ECG recording. The only exception are recordings 201 and 202, which are both from the same patient.

| Tab | Purpose |
| --- | --- |
| ECG Explorer | The user can: select a patient, review recording metadata, choose ECG leads and explore the recordings with a time range. |
| Arrhythmia Analysis | The user can: select a patient, view annotation beat counts and percentages, compare heartbeat types, and review non-normal heartbeats in that patient. |
| Arrhythmia Prediction | The user can: select a patient who was excluded from training, retrieve the beat classifications and compare predictions with actual labels/annotations. Users can also select the type of predicted classification and visualize the corresponding heartbeats|

## Setup and Installation 

Make a virtual environment

```bash
python -m venv capstone_venv
```

Activate the environment on macOS/Linux: 
```bash
source capstone_venv/bin/activate
```

Activate the environment on On Windows PowerShell:

```powershell
.\capstone_venv\Scripts\Activate.ps1
```

Install the dependencies
```bash
python -m pip install -r requirements.txt
```

Launch the dashboard:

```bash
python -m streamlit run ecg_app.py
```

Go to any browser and type in `http://localhost:85011`


Note that a pre-trained model is already included. However, the user can train and save another model by running:
```bash
python train_model.py
```

## Project structure

```text
capstone/
├── ecg_app.py                             # Streamlit entry point and navigation
├── app_pages/
│   └── ecg_explorer_page.py               # ECG waveform explorer
│   └── arrhythmia_analysis_page.py        # Reference annotation analysis
│   └── arrhythmia_prediction_page.py      # CNN inference and prediction visualization
├── data/
│   └── data_loader.py                     # Dataset download and local path
├── styles/
│   └── style.py                           # Shared Streamlit styling
├── models/
│   └── preprocess_beats.py                # Heartbeat and label extractions
│   └── train_model.py                     # Data splitting, and training and evaluation of CNN
│   └── ecg_model.pth                      # Saved model
└── README.md                              # Documentation
```

## CNN Methodology

### Preprocessing

ECG recordings and annotations are loaded from the MIT-BIH Arrhythmia Database using WFDB.

- Only recordings containing the MLII lead are used.
- Each heartbeat is extracted using 108 samples before and 180 samples after the annotated heartbeat, resulting in a 288 sample (0.8 second) window.
- Incomplete segments and invalid measurements are excluded.
- Heartbeats are classified as normal (0) or non-normal (1).
- Heartbeats with annotations that aren't related to individual heartbeats (ex: paced beats, unclassifiable beats, fusion of paced beats, and non-heartbeat annotations) are excluded from training.

### Training and Testing Split

The training and testing datasets are split approximately 70/30 by patient recordings to prevent data leakage. Recordings 201 and 202 are kept together because they belong to the same patient.

Both datasets are normalized using the mean and standard deviation of the training data.

| Dataset | Recordings | Normal | Non-normal | Total Heartbeats |
| --- | ---: | ---: | ---: | ---: |
| Training | 32 | 53,203 | 16,958 | 70,161 |
| Testing | 14 | 21,554 | 9,426 | 30,980 |
| **Total** | **46** | **74,757** | **26,384** | **101,141** |

### CNN Architecture

A one-dimensional convolutional neural network (1D CNN) was developed using PyTorch to perform binary heartbeat classification. The 1D CNN consists of two convolutional layers with ReLU activation and max pooling, followed by three fully connected layers and a sigmoid output to classify heartbeats as normal or non-normal.

The image below shows the architecture of the model.

![Architecture](media/model_architecture.png)

**Training Parameters**

| Parameter | Value |
| --- | --- |
| Loss Function | Binary Cross-Entropy |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 100 |
| Classification Threshold | 0.5 |

### Model Evaluation

The trained model is evaluated on held-out patient recordings using accuracy, precision, recall, F1-score, and a confusion matrix.

The trained weights, normalization parameters, and recording IDs are saved in a `.pth` file and loaded by the Streamlit application to generate predictions without retraining the model.

## Results

Several model configurations were evaluated on 30,980 heartbeats from 14 held-out recordings.

| Total Predictions | Correct Predictions | Accuracy | Precision | Recall | F1-Score |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 30,980 | 27,247 | 87.95% | 81.45% | 78.21% | 0.7980 | 


### Confusion Matrix

| Actual / Predicted | Normal | Non-normal |
| --- | ---: | ---: |
| Normal | 19,875 | 1,679 |
| Non-normal | 2,054 | 7,372 |


## References

- PhysioNet: [MIT-BIH Arrhythmia Database v1.0.0](https://physionet.org/content/mitdb/1.0.0/)
- [WFDB Python documentation](https://wfdb.readthedocs.io/)
- [PyTorch documentation](https://docs.pytorch.org/docs/stable/index.html)
- [Streamlit documentation](https://docs.streamlit.io/)
- [Plotly Python documentation](https://plotly.com/python/)

## Acknowledgements
I used AI to help me come up with this capstone idea and find the dataset and link me to resources.