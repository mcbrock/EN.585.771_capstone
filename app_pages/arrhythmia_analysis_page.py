'''
Script Purpose: Page to display and interact with arrhythmias in ECG data
Author: Mayalen Brock
'''

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import wfdb

from styles.style import change_style

# main function
def arrhythmia_analysis(patient_record, patient_annotations):
    st.subheader(
        f"Patient {patient_record.record_name} Arrhythmia Analysis"
    )

    # sampling frequency 
    fs = patient_record.fs

    # make a df of all of the annotation information 
    annotations_df = pd.DataFrame({
        "sample": patient_annotations.sample,
        "symbol": patient_annotations.symbol,
        "description": patient_annotations.description
    })

    # symbols that represent individual heartbeats (discard other ones like rhythm change, etc 
    # that don't have to do with individual heart beat types)
    valid_beats = [
        "N", "L", "R", "B", "A", "a", "J", "S",
        "V", "r", "F", "e", "j", "n", "E",
        "/", "f", "Q"
    ]

    # keep only heartbeat annotations
    annotations_df = annotations_df[annotations_df["symbol"].isin(valid_beats)]

    # put sample numbers in terms of seconds
    annotations_df["time"] = annotations_df["sample"] / fs

    ### Get summary stats

    total_beats = len(annotations_df)

    normal_beats = len(annotations_df[annotations_df["symbol"] == "N"])

    # non normal = everything else
    non_normal_beats = total_beats - normal_beats

    normal_percentage = normal_beats / total_beats * 100

    non_normal_percentage = non_normal_beats / total_beats * 100

    num_beat_types = annotations_df["symbol"].nunique()

    # display metrics
    col1, col2, col3 = st.columns(3)

    # make metric titles bigger
    change_style('[data-testid="stMetricLabel"] p', "20px")

    with col1:
        with st.container(border=True):
            st.metric("Total Heartbeats", total_beats)

    with col2:
        with st.container(border=True):
            st.metric("Normal Beats", normal_beats)

    with col3:
        with st.container(border=True):
            st.metric("Non-normal Beats", non_normal_beats)


    col4, col5, col6 = st.columns(3)

    with col4:
        with st.container(border=True):
            st.metric("Normal Beats (%)", f"{round(normal_percentage, 2)}%")

    with col5:
        with st.container(border=True):
            st.metric("Non-normal Beats (%)", f"{round(non_normal_percentage, 2)}%")

    with col6:
        with st.container(border=True):
            st.metric("Heartbeat Types", num_beat_types)

    # get beat types and their counts
    beat_types = annotations_df["description"].value_counts()

    # convert the type and counts into a dataframe
    beat_types = beat_types.reset_index()

    # plot counts and types in bar chart
    fig = px.bar(
        beat_types,
        x="count",
        y="description",
        color="description",
        orientation="h",
        log_x=True,
        text="count",
        title="<b>Heartbeat Classification Distribution</b>"
    )

    fig.update_layout(
        height=450,
        title_font_size=28,
        title_x=0.5,
        showlegend=False,
        yaxis_title="",
        xaxis_title="Number of Heartbeats (Log Scale)"
    )

    # x-axis labels
    fig.update_xaxes(
        title_font_size=20,
        tickfont_size=16
    )

    fig.update_yaxes(autorange="reversed", title_font_size=20, tickfont_size=16)

    fig.update_traces(
        textposition="outside",
        textfont_size=16,
        cliponaxis=False
    )

    st.plotly_chart(fig)


    ### Display examples of non normal beat types

    # make text a little bigger in the components
    change_style('[data-testid="stSelectbox"] label p', "22px")
    change_style('[data-testid="stSelectbox"] div[data-baseweb="select"] span', "22px")

    st.subheader("Heartbeat Type Explorer")

    # only show irregular heart beats
    irregular_beats_df = beat_types[beat_types["description"] != "Normal beat"]

    available_types = irregular_beats_df["description"]

    # choose heart beat type and display metrics
    with st.container(border=True):

        selected_beat_type = st.selectbox("Choose Heartbeat Type", available_types)

        filtered_beats = annotations_df[annotations_df["description"] == selected_beat_type]

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Total Occurrences", len(filtered_beats))

        with col2:
            st.metric("Percentage of All Beats", f"{round(len(filtered_beats) / total_beats * 100, 2)}%")

    occurrence_dropdown_options = []

    # get all of the beats for that heartbeat type
    for i in range(len(filtered_beats)):
        # get individual beat 
        beat = filtered_beats.iloc[i]
        occurrence_label = f"occurrence {i+1} at {round(beat["time"], 2)} seconds"

        # add to dropdown options
        occurrence_dropdown_options.append(occurrence_label)

    # choose the heart beat occurance
    with st.container(border=True):
        selected_occurrence = st.selectbox("Choose Heartbeat Occurrence:", occurrence_dropdown_options)

        # get index of the selected occurrence 
        occurrence_index = occurrence_dropdown_options.index(selected_occurrence)

        # find where that exact occurrence is 
        beat = filtered_beats.iloc[occurrence_index]

        # get sample num and time of specific beat
        beat_sample = int(beat["sample"]) 
        beat_time = beat["time"]

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Selected Occurrence", f"{occurrence_index + 1} of {len(occurrence_dropdown_options)}")

        with col2:
            st.metric("Heartbeat Timestamp", f"{round(beat_time, 2)} s")

    ### Plot 2 seconds before and after the heartbeat

    # turn time into samples 
    surrounding_samples = int(2 * fs)

    # calculate start and end samples
    start_sample = beat_sample - surrounding_samples
    end_sample = beat_sample + surrounding_samples

    # account for edge cases
    if start_sample < 0:
        start_sample = 0

    if end_sample > patient_record.sig_len:
        end_sample = patient_record.sig_len
   
    # create time axis (in seconds)
    time = np.arange(start_sample, end_sample) / fs

    # get a lead value
    if "MLII" in patient_record.sig_name:
        lead_index = patient_record.sig_name.index("MLII")
    else:
        lead_index = 0


    # Get signal corresponding to the right lead
    signal = patient_record.p_signal[:, lead_index]

    # get the right time section of the signal
    arrhythmia_signal = signal[start_sample:end_sample]

    # plot arrhythmia ECG
    fig = px.line(
        x=time,
        y=arrhythmia_signal,
        title=f"<b>{selected_beat_type} — MLII</b>",
        labels={
            "x": "Time (seconds)",
            "y": "Amplitude (mV)"
        }
    )

    # mark the selected heartbeat
    fig.add_vline(
        x=beat_time,
        line_color="red",
        line_dash="dash",
        annotation_text=beat["symbol"]
    )

    fig.update_layout(
        height=450,
        title_font_size=28,
        title_x=0.5,
        title_xanchor="center"
    )

    st.plotly_chart(fig)