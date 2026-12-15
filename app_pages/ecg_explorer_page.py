'''
Script Purpose: A page to explore and interact with patients' ECG recordings
Author: Mayalen Brock
'''

import wfdb
import matplotlib.pyplot as plt
import plotly.express as px #using plotly to make the graph dynamic
import numpy as np
import streamlit as st
from pathlib import Path
import os

from styles.style import change_style

def ecg_explorer(patient_record, selected_patient_num):

    # sampling frequency
    fs = patient_record.fs

    # total duration (length/sampling freq)
    total_duration = patient_record.sig_len/fs

    leads = patient_record.sig_name

    st.subheader(f"Patient's {selected_patient_num} ECG Explorer")

    # Display information about the recordings

    col1, col2, col3 = st.columns(3)

    # make metric titles bigger
    change_style('[data-testid="stMetricLabel"] p', "20px")

    with col1:
        with st.container(border=True):
            st.metric("Sampling Frequency", f"{fs} Hz")

    with col2:
        with st.container(border=True):
            st.metric("Recording Duration", f"{round(total_duration / 60, 2)} mins")

    with col3:
        with st.container(border=True):
            st.metric("Number of Leads", patient_record.n_sig)


    st.markdown("##### Choose Lead Type(s):")

    selected_leads = st.multiselect("Choose Lead Type", leads, label_visibility="collapsed")

    # a slider to change the time range
    st.markdown("##### Choose a Time Duration:")

    # have user choose the time:
    start_time, end_time = st.slider(
        "Choose a Time Duration",
        min_value=0,
        max_value=int(total_duration),
        value=(0, 10), # default is the 1st 10 seconds
        label_visibility="collapsed"
    )

    # get the samples based on time
    start_sample = int(start_time * fs)
    end_sample = int(end_time * fs)

    time = np.arange(start_sample, end_sample) / fs

    # plot each selected lead
    for lead in selected_leads:

        # Find the corresponding signal
        lead_index = leads.index(lead) 

        # Get signal corresponding to the right lead
        signal = patient_record.p_signal[:, lead_index]

        # get the right time section of the signal
        selected_signal = signal[start_sample:end_sample]

        # create plot
        fig = px.line(
            x=time,
            y=selected_signal,
            title=f"{lead} Lead",
            labels={
                "x": "Time (seconds)",
                "y": "Amplitude (mV)"
            }
        )

        fig.update_layout(
            title_font_size=28,
            title_x=0.5,
            title_xanchor="center"
        )

        fig.update_xaxes(rangeslider_visible=True)
  
        st.plotly_chart(fig)
