# Capstone Project: ECG Analysis and Arrhythmia Prediction

**Author:** Mayalen Brock  
**Course:** EN.585.771 Biomedical Data Science

**Presentation and Demo:** 
[Watch Presentation](media/Capstone_presentation.mp4)
[Watch Demo Video](media/Capstone_demo.mp4)
[Presentation Slides](media/capstone_powerpoint.pptx)

## Project Overview

This project is an interactive Streamlit application for exploring ECG recordings, analyzing heartbeat classifications, and predicting normal and non-normal heartbeats using a convolutional neural network (CNN). The application uses the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/), which contains 48 ECG recordings from 47 subjects with expert heartbeat annotations.

## Setup and Installation

Clone the repository and navigate to the project directory.

```bash
git clone https://github.com/mcbrock/EN.585.771_capstone.git
cd EN.585.771_capstone
python3 -m venv capstone_venv
source capstone_venv/bin/activate
pip install -r requirements.txt
unzip data/mit-bih-arrhythmia-database-1.0.0.zip -d data/
streamlit run ecg_app.py
```

Then open any browser and type in `http://localhost:8501`

The dataset is automatically downloaded when the application is first launched. A trained model is included, so retraining is not required, but can be done using [this script](models/train_model.py).

## Application Features

- **ECG Explorer:** Explore patient ECG recording information, select ECG leads, and visualize different ECG signals.
- **Arrhythmia Analysis:** Examine heartbeat distributions and visualize individual annotated heartbeats.
- **Arrhythmia Prediction:** Generate predictions on held-out recordings, compare actual and predicted classifications, and investigate prediction classifications.

## Data Preparation and CNN Methodology

Only relevant heartbeat type annotations were kept, but they importantly kept their original locations in the ECG signal. For machine learning, only recordings with the MLII lead were included, as well as including only valid signals

Each individual heartbeat got extracted into 288 sample windows (0.8 s) and were labelled normal or non-normal. The data was then split approximately 70% training and 30% testing by patient to avoid data leakage and normalized using the training mean and standard deviation.

A 1D CNN was built using PyTorch with two convolutional layers, max pooling, three fully connected layers, and a sigmoid output.

## Model Performance

The model was evaluated on 30,980 heartbeats from 14 held-out recordings.

| Accuracy | Precision | Recall | F1-Score |
| --- | --- | --- | --- |
| 87.95% | 81.45% | 78.21% | 0.7980 |


## Acknowledgements
I used AI to help me come up with this capstone idea and find the dataset and link me to resources.