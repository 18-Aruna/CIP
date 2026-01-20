import numpy as np
from scipy.signal import butter, filtfilt
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# Butterworth Bandpass Filter
# --------------------------------------------------
def butter_bandpass_filter(signal, lowcut=0.5, highcut=30, fs=128, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist

    b, a = butter(order, [low, high], btype='band')
    filtered_signal = filtfilt(b, a, signal)

    return filtered_signal


# --------------------------------------------------
# Apply Bandpass Filter to Entire EEG Dataset
# --------------------------------------------------
def apply_bandpass_filter(eeg_data, fs=128):
    filtered_data = np.zeros_like(eeg_data)

    for subj in range(eeg_data.shape[0]):
        for trial in range(eeg_data.shape[1]):
            for ch in range(eeg_data.shape[2]):
                filtered_data[subj, trial, ch] = butter_bandpass_filter(
                    eeg_data[subj, trial, ch],
                    fs=fs
                )

    return filtered_data


# --------------------------------------------------
# Window Segmentation
# --------------------------------------------------
def segment_eeg(eeg_data, window_size=256, step_size=128):
    segments = []

    for subj in range(eeg_data.shape[0]):
        for trial in range(eeg_data.shape[1]):
            signal = eeg_data[subj, trial]
            total_samples = signal.shape[1]

            for start in range(0, total_samples - window_size, step_size):
                segment = signal[:, start:start + window_size]
                segments.append(segment)

    return np.array(segments)


# --------------------------------------------------
# Channel Normalization and Standardization
# --------------------------------------------------
def normalize_and_standardize(eeg_segments):
    num_segments = eeg_segments.shape[0]
    reshaped = eeg_segments.reshape(num_segments, -1)

    scaler = StandardScaler()
    normalized = scaler.fit_transform(reshaped)

    return normalized.reshape(eeg_segments.shape)


# --------------------------------------------------
# Main Preprocessing Pipeline
# --------------------------------------------------
def preprocess_eeg(eeg_data, fs=128):
    print("Step 1: Applying Butterworth bandpass filtering...")
    filtered_eeg = apply_bandpass_filter(eeg_data, fs)

    print("Step 2: Segmenting EEG signals into windows...")
    segmented_eeg = segment_eeg(filtered_eeg)

    print("Step 3: Normalizing and standardizing EEG data...")
    preprocessed_eeg = normalize_and_standardize(segmented_eeg)

    return preprocessed_eeg


# --------------------------------------------------
# Test Run (Optional)
# --------------------------------------------------
if __name__ == "__main__":
    from module1_data_loading import load_deap_dataset

    eeg_data, labels, subjects = load_deap_dataset("../data/raw")
    eeg_preprocessed = preprocess_eeg(eeg_data)

    print("Final preprocessed EEG shape:", eeg_preprocessed.shape)
