'''
Script Purpose: This is a function to preprocess beats for the neural network
Author: Mayalen Brock
'''
import wfdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

# get relevant annotations (https://physionet.org/static/lightwave/doc/annotations.html)
relevant_beat_symbols = [
    "N", "L", "R", "B", "A", "a", "J", "S",
    "V", "r", "F", "e", "j", "n", "E"
]

# parse individual from a recording
def get_heartbeats(patient_record, patient_annotations):

    x = [] # waveforms
    y = [] # labels
    beat_samples = [] # sample locations

    # sampling frequency
    fs = patient_record.fs

    # for the predictions, only use MLII recordings (to reduce complexity)
    if "MLII" not in patient_record.sig_name or fs != 360:
        return np.empty((0, 200)), np.array([]), np.array([])

    # get the MLII ECG signal
    lead_index = patient_record.sig_name.index("MLII")

    # get actual signal
    signal = patient_record.p_signal[:, lead_index]

    # make annotations df
    annotations_df = pd.DataFrame({
            "sample": patient_annotations.sample,
            "symbol": patient_annotations.symbol,
            "description": patient_annotations.description
        })

    # only keep relevant beat types
    annotations_df = annotations_df[annotations_df["symbol"].isin(relevant_beat_symbols)]

    # num samples before and after heartbeat 
    # source: https://www.researchgate.net/figure/ECG-for-one-normal-heartbeat-showing-the-amplitudes-and-time-durations-of-P-QRS-and-T_fig1_266523018
    samples_before = int(fs*.3) # 0.3 seconds before R peak
    samples_after = int(fs*.5) # 0.5 seconds for the rest of heartbeat

    # go through each relevant annotated heartbeat in patient's ECG recording
    for i in range(len(annotations_df)):

        # get the heartbeat's annotation
        beat_info = annotations_df.iloc[i]

        beat_sample = int(beat_info["sample"])
        beat_symbol = beat_info["symbol"]

        # calculate start and end samples (0.3 before + 0.5 after)
        start_sample = beat_sample - samples_before
        end_sample = beat_sample + samples_after

        # only include full heartbeats 
        if start_sample < 0:
            continue

        if end_sample > len(signal):
            continue

        # get the heartbeat
        beat = signal[start_sample:end_sample]

        # make sure all voltage measurements are valid
        if np.any(np.isnan(beat)) or np.any(np.isinf(beat)):
            continue

        # add valid heartbeat to data
        x.append(beat)

        # store the beat sample number
        beat_samples.append(beat_sample)

        # add classification label: normal = 0, non normal = 1
        if beat_symbol == "N":
            y.append(0)
        else:
            y.append(1)

    # make sure everything is a numpy array
    x = np.array(x)
    y = np.array(y)
    beat_samples = np.array(beat_samples)

    return x, y, beat_samples
