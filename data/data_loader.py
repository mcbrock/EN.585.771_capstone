'''
Script Purpose: Function to download the data if it's not already there
Author: Mayalen Brock
'''

from pathlib import Path
import os
import wfdb
import time


def download_dataset():

    data_folder = Path(__file__).resolve().parent / "mit-bih-arrhythmia-database-1.0.0"

    # Create folder if it doesn't exist
    data_folder.mkdir(exist_ok=True)

    # Find all recordings
    recordings_all = []

    for file in os.listdir(data_folder):
        name, extension = os.path.splitext(file)

        # only add recordings if it has all of the required file formats
        if (extension == ".hea" and os.path.exists(data_folder / (name + ".dat")) and os.path.exists(data_folder / (name + ".atr"))):
            recordings_all.append(name)

    # Download dataset if recordings are missing
    if len(recordings_all) < 48:

        print("Downloading MIT-BIH Arrhythmia Database...")

        max_attempts = 3

        for attempt in range(max_attempts):

            try:

                wfdb.dl_database(
                    "mitdb",
                    dl_dir=str(data_folder),
                    overwrite=False
                )

                print("Dataset downloaded successfully.")
                break

            except Exception as error:

                print(f"Download attempt {attempt + 1} failed.")
                print(error)

                if attempt == max_attempts - 1:
                    raise RuntimeError(
                        "Unable to download the dataset. "
                        "Please try again later."
                    ) from error

                print("Retrying in 5 seconds...")
                time.sleep(5)

    return data_folder