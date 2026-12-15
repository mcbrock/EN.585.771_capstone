'''
Script Purpose: The entrypoint in the app
Author: Mayalen Brock
'''

import streamlit as st

# have a wide layout
st.set_page_config(page_title="ECG Analysis",layout="wide")

st.title("ECG Analysis")


# have initialization message
with st.spinner("Initializing application. Please wait...", show_time=True):
    import wfdb
    import numpy as np
    from pathlib import Path
    import os

    from styles.style import change_style

    from app_pages.ecg_explorer_page import ecg_explorer
    from app_pages.arrhythmia_analysis_page import arrhythmia_analysis
    from app_pages.arrhythmia_prediction_page import arrhythmia_prediction

    from data.data_loader import download_dataset


try:
    # download the data
    with st.spinner("Preparing ECG dataset...", show_time=True):
        data_folder = download_dataset()

except RuntimeError as error:
    st.error(str(error))
    st.stop()

# Find all recordings
recordings_all = []

for file in os.listdir(data_folder):
    name, extension = os.path.splitext(file)

    # only add recordings if it has all of the required file formats
    if (extension == ".hea" and os.path.exists(data_folder / (name + ".dat")) and os.path.exists(data_folder / (name + ".atr"))):
        recordings_all.append(name)

# put the records in numerical order
recordings_all.sort()

# make tabs bigger
change_style('[data-testid="stButtonGroup"] button p', font_size="20px", font_weight="bold")

# create navigation at the top
selected_tab = st.segmented_control(
    "Navigation",
    [
        "ECG Explorer",
        "Arrhythmia Analysis",
        "Arrhythmia Prediction"
    ],
    default="ECG Explorer",
    label_visibility="collapsed"
)

# only show the patient dropdown default for the first two pages
if selected_tab in ["ECG Explorer", "Arrhythmia Analysis"]:

    st.markdown("##### Choose a Patient Number:")

    selected_patient_num = st.selectbox("Select Patient Number", recordings_all,label_visibility="collapsed")

    # Load selected patient's ECG recording
    patient_record = wfdb.rdrecord(str(data_folder / selected_patient_num))


# display the right page based on tab clicked
if selected_tab == "ECG Explorer":
    ecg_explorer(patient_record, selected_patient_num)

elif selected_tab == "Arrhythmia Analysis":
    # Load annotations
    patient_annotations = wfdb.rdann(
        str(data_folder / selected_patient_num),
        "atr",
        return_label_elements=["symbol", "description"]
    )
    arrhythmia_analysis(patient_record, patient_annotations)

elif selected_tab == "Arrhythmia Prediction":
    arrhythmia_prediction()