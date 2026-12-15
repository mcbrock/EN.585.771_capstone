'''
Script Purpose: Page to display and interact with predicted heart beats from the 
pre-trained CNN
Author: Mayalen Brock
'''

import streamlit as st
import torch
import wfdb
import numpy as np
import pandas as pd
import plotly.express as px
from torch.utils.data import TensorDataset
import plotly.graph_objects as go

from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score,f1_score,confusion_matrix

from models.train_model import Net
from models.preprocess_beats import get_heartbeats
from data.data_loader import download_dataset
from styles.style import change_style


# load in pretrained model (and cache it)
@st.cache_resource
def load_model():

    # path to saved model
    model_path = Path(__file__).resolve().parent.parent / "models" / "ecg_model.pth"

    # load saved model information
    saved_model = torch.load(model_path, map_location="cpu", weights_only=True)

    # initialize neural network
    net = Net()

    # load trained weights
    net.load_state_dict(saved_model["model_state"])

    # set model to evaluation mode
    net.eval()

    return net, saved_model

def arrhythmia_prediction():

    st.subheader("Arrhythmia Prediction")

    # load trained model
    net, saved_model = load_model()

    # get just the test recordings
    test_recordings = saved_model["test_recordings"]

    st.markdown("##### Choose Patient Recording:")

    # get user to select a recording
    selected_patient_num = st.selectbox("Choose Patient Recording:", test_recordings, label_visibility="collapsed")

    st.markdown("##### Note: This recording was not used to train the model.")

    st.markdown(f"##### Selected recording: {selected_patient_num}")

    # get patient recording
    data_folder = download_dataset()

    # get selected patient's ECG recording
    patient_record = wfdb.rdrecord(str(data_folder / selected_patient_num))

    # load annotations for patient and their descriptions
    patient_annotations = wfdb.rdann(str(data_folder / selected_patient_num), "atr", return_label_elements=["symbol", "description"])

    # get patient's heartbeats and their classifications
    x, y, beat_samples = get_heartbeats(patient_record, patient_annotations)

    # make sure the recording contains the right lead 
    # (it should already be filtered out, but this is a safety check)
    if "MLII" not in patient_record.sig_name:
        st.warning(
            "This recording does not contain an MLII lead. "
            "The prediction model requires MLII."
        )
        return

    # make sure there are valid signals
    if len(x) == 0:
        st.warning("No eligible heartbeats found.")
        return

    ### Normalize the ecg recordings

    train_mean = saved_model["train_mean"]
    train_std = saved_model["train_std"]

    # normalize ECG measurements
    x_normalized = (x - train_mean) / train_std

    # reshape for the model
    num_channels = 1
    num_samples = x_normalized.shape[1]

    x_normalized = x_normalized.reshape(len(x_normalized), num_channels, num_samples)
    y = y.reshape(len(y), 1)

    # create tensor dataset
    predictionDataset = TensorDataset(torch.Tensor(x_normalized), torch.Tensor(y))

    # create DataLoader
    predictionloader = torch.utils.data.DataLoader(
        predictionDataset,
        batch_size=100,
        shuffle=False,
        num_workers=0
    )

    ### Start prediction

    # Set neural network to evaluation mode
    net.eval()

    actual_labels = []
    predicted_labels = []
    prediction_scores = []

    with torch.no_grad():

        for i, data in enumerate(predictionloader, 0):

            # get inputs and labels
            inputs, labels = data

            # make predictions
            outputs = net(inputs)

            # classify each heartbeat
            predictions = (outputs >= 0.5).int()

            # store actual and predicted classifications
            for j in range(len(labels)):

                actual_labels.append(labels[j].item())
                predicted_labels.append(predictions[j].item())
                prediction_scores.append(outputs[j].item())

    # make a df of the patient's recording prediction info 
    predictions_df = pd.DataFrame({
        "sample": beat_samples,
        "time": beat_samples / patient_record.fs,
        "actual": actual_labels,
        "predicted": predicted_labels,
        "score": prediction_scores
    })

    # find out which predictions are actually right
    predictions_df["correct"] = (predictions_df["actual"] == predictions_df["predicted"])

    ### Calculate stats

    total_beats = len(predictions_df)

    predicted_normal = len(predictions_df[predictions_df["predicted"] == 0])

    predicted_non_normal = len(predictions_df[predictions_df["predicted"] == 1])

    accuracy = accuracy_score(actual_labels, predicted_labels)

    precision = precision_score(actual_labels, predicted_labels, zero_division=0)

    recall = recall_score(actual_labels, predicted_labels, zero_division=0)

    f1 = f1_score(actual_labels, predicted_labels, zero_division=0)

    # Display the summary stats

    st.subheader("Prediction Summary")

    change_style('[data-testid="stMetricLabel"] p', "20px")

    col1, col2, col3 = st.columns(3)
    with col1:
        with st.container(border=True):
            st.metric("Total Heartbeats", total_beats)

    with col2:
        with st.container(border=True):
            st.metric("Predicted Normal", predicted_normal)

    with col3:
        with st.container(border=True):
            st.metric("Predicted Non-normal", predicted_non_normal)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        with st.container(border=True):
            st.metric("Accuracy", f"{round(accuracy * 100, 2)}%")

    with col2:
        with st.container(border=True):
            st.metric("Precision", f"{round(precision * 100, 2)}%")

    with col3:
        with st.container(border=True):
            st.metric("Recall", f"{round(recall * 100, 2)}%")

    with col4:
        with st.container(border=True):
            st.metric("F1 Score", f"{round(f1 * 100, 3)}")

    # actual classifications
    actual_normal = len(predictions_df[predictions_df["actual"] == 0])
    actual_non_normal = len(predictions_df[predictions_df["actual"] == 1])

    # predicted classifications
    predicted_normal = len(predictions_df[predictions_df["predicted"] == 0])
    predicted_non_normal = len(predictions_df[predictions_df["predicted"] == 1])

    # make df for predictions vs actual classifications
    comparison_df = pd.DataFrame([
        {
            "Classification": "Actual",
            "Normal": actual_normal,
            "Non-normal": actual_non_normal
        },
        {
            "Classification": "Predicted",
            "Normal": predicted_normal,
            "Non-normal": predicted_non_normal
        }
    ])

    # create stacked bar chart
    fig = px.bar(
        comparison_df,
        x=["Normal", "Non-normal"],
        y="Classification",
        orientation="h",
        barmode="stack",
        text_auto=True,
        title="<b>Actual vs. Predicted Heartbeats</b>",
    )

    fig.update_xaxes(
        title_font_size=20,
        tickfont_size=16
    )

    fig.update_yaxes(title_font_size=20, tickfont_size=16)
    
    fig.update_traces(
        textposition="outside",
        textfont_size=16,
        cliponaxis=False
    )

    fig.update_layout(
        legend_font_size=20,
        legend_title_text="Heartbeat Classification",
        legend_title_font_size=24,
        title_font_size=28,
        title_x=0.5,
        title_xanchor="center"
    )

    st.plotly_chart(fig)

    st.divider()

    st.subheader("Heartbeat Prediction Explorer")

    st.markdown("##### Choose Prediction Result:")

    # select prediction type
    selected_type = st.selectbox(
        "Choose Prediction Result:",
        [
            "All Heartbeats",
            "Correct Predictions",
            "Incorrect Predictions",
            "False Positives",
            "False Negatives"
        ],
        label_visibility="collapsed"
    )

    # filter predictions based on dropdown
    if selected_type == "All Heartbeats":
        selected_predictions = predictions_df

    elif selected_type == "Correct Predictions":
        selected_predictions = predictions_df[predictions_df["actual"] == predictions_df["predicted"]]

    elif selected_type == "Incorrect Predictions":
        selected_predictions = predictions_df[predictions_df["actual"] != predictions_df["predicted"]]

    elif selected_type == "False Positives": # predicted non normal but actually normal
        selected_predictions = predictions_df[(predictions_df["actual"] == 0) & (predictions_df["predicted"] == 1)]

    elif selected_type == "False Negatives": # predicted normal but actually non normal
        selected_predictions = predictions_df[(predictions_df["actual"] == 1) & (predictions_df["predicted"] == 0)]

    if len(selected_predictions) == 0:
        st.info("There are no heartbeats that match this selection. Please try another option")

    st.markdown(f"#### Total Occurrences: {len(selected_predictions)}")

    # give the user the ability to see a certain occurance of the type they selected
    occurance_options = []
    for i in range (len(selected_predictions)):

        # get the signal
        beat_signal = selected_predictions.iloc[i]

        # get the occurance's actual and predicted classification 
        if beat_signal["actual"] == 0:
            actual_classification = "Normal"
        else:
            actual_classification = "Non-normal"
    
        if beat_signal["predicted"] == 0:
            predicted_classification = "Normal"
        else:
            predicted_classification = "Non-normal"

        # create the dropdown option 
        label = f"Occurance {i+1} | Actual: {actual_classification} | Predicted: {predicted_classification}"

        occurance_options.append(label)

    st.markdown("##### Choose Occurance:")

    # have user select a specific occurance
    selected_predicted_occurance = st.selectbox("Choose Occurance", occurance_options, label_visibility="collapsed")

    # Make sure an occurrence is selected
    if selected_predicted_occurance is None:
        st.info("Please select a heartbeat occurrence.")
        return

    # get the information of the occurance 
    occurance_index = occurance_options.index(selected_predicted_occurance)
    beat_info = selected_predictions.iloc[occurance_index]

    # get the occurance's actual and predicted classification 
    if beat_info["actual"] == 0:
        actual_classification = "Normal"
    else:
        actual_classification = "Non-normal"

    if beat_info["predicted"] == 0:
        predicted_classification = "Normal"
    else:
        predicted_classification = "Non-normal"

    # get prediction score
    prediction_score = beat_info["score"]

    # Display standard information about the occurance
    col1, col2, col3 = st.columns(3)

    # make metric titles bigger
    change_style('[data-testid="stMetricLabel"] p', "20px")

    with col1:
        with st.container(border=True):
            st.metric("Actual Classification", actual_classification)

    with col2:
        with st.container(border=True):
            st.metric("Predicted Classification", predicted_classification)

    with col3:
        with st.container(border=True):
            st.metric("Prediction Score", round(prediction_score, 4))

    ### Get the raw ECG signal of the occurance

    beat_sample = beat_info["sample"]
    beat_time = beat_info["time"]

    fs = patient_record.fs

    # turn time into samples 
    surrounding_samples = int(2 * fs)

    # Calculate start and end samples
    start_sample = beat_sample - surrounding_samples
    end_sample = beat_sample + surrounding_samples

    # account for edge cases
    if start_sample < 0:
        start_sample = 0

    if end_sample > patient_record.sig_len:
        end_sample = patient_record.sig_len
    
    # create time axis (in seconds)
    time_range = np.arange(start_sample, end_sample) / fs

    # Find the mlii signal 
    lead_index = patient_record.sig_name.index("MLII") 

    # Get signal corresponding to the right lead
    signal = patient_record.p_signal[:, lead_index]

    # get the right time section of the signal
    prediction_signal = signal[start_sample:end_sample]

    # make correct predictions green and incorrect ones red
    if beat_info["actual"] == beat_info["predicted"]:
        color = "#4ADE80"
    else:
        color = "#F87171"

    ### Plot the ECG
    
    fig = px.line(
        x=time_range,
        y=prediction_signal,
        title="<b>Selected Heartbeat Prediction — MLII</b>",
        labels={
            "x": "Time (seconds)",
            "y": "Amplitude (mV)"
        }
    )

    # color the selected heartbeat
    fig.add_vline(
        x=beat_time,
        line_color=color,
        line_width=3,
        line_dash="dash",
        annotation_text="Selected Heartbeat"
    )

    fig.update_layout(
        height=450,
        title_font_size=28,
        title_x=0.5,
        title_xanchor="center"
    )

    fig.update_xaxes(title_font_size=20, tickfont_size=16)
    fig.update_yaxes(title_font_size=20, tickfont_size=16)

    st.plotly_chart(fig)