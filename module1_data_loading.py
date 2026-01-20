import os
import pickle
import numpy as np

# Path to raw EEG data
DATA_PATH = "../data/raw"

def load_deap_dataset(data_path):
    eeg_data = []
    eeg_labels = []
    subject_ids = []

    for file in sorted(os.listdir(data_path)):
        if file.endswith(".dat"):
            file_path = os.path.join(data_path, file)

            with open(file_path, 'rb') as f:
                subject_data = pickle.load(f, encoding='latin1')

            data = subject_data['data']      # EEG signals
            labels = subject_data['labels']  # Emotion labels

            eeg_data.append(data)
            eeg_labels.append(labels)
            subject_ids.append(file.replace(".dat", ""))

            print(f"Loaded {file}: EEG shape {data.shape}, Labels shape {labels.shape}")

    return np.array(eeg_data), np.array(eeg_labels), subject_ids


if __name__ == "__main__":
    eeg_data, eeg_labels, subjects = load_deap_dataset(DATA_PATH)

    print("\nSummary:")
    print("Total subjects:", len(subjects))
    print("EEG data shape:", eeg_data.shape)
    print("Labels shape:", eeg_labels.shape)
