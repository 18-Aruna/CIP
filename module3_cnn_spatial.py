import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv1D, MaxPooling1D,
    Flatten, Dense
)

# --------------------------------------------------
# CNN MODEL FOR SPATIAL FEATURE EXTRACTION
# --------------------------------------------------
def build_spatial_cnn(input_shape):
    """
    CNN model to learn spatial relationships
    between EEG channels.
    
    Input shape  : (channels, time_samples)
    Output       : Spatial feature vector
    """

    inputs = Input(shape=input_shape)

    # First convolution block
    x = Conv1D(filters=32, kernel_size=3, activation='relu')(inputs)
    x = MaxPooling1D(pool_size=2)(x)

    # Second convolution block
    x = Conv1D(filters=64, kernel_size=3, activation='relu')(x)
    x = MaxPooling1D(pool_size=2)(x)

    # Flatten and dense layer
    x = Flatten()(x)
    spatial_features = Dense(128, activation='relu')(x)

    model = Model(inputs=inputs, outputs=spatial_features)
    return model


# --------------------------------------------------
# APPLY CNN TO EEG DATA
# --------------------------------------------------
def extract_spatial_features(eeg_data):
    """
    Extract spatial EEG features using CNN.
    
    Input  : Preprocessed EEG data
             shape (samples, channels, time)
    Output : Spatial feature vectors
    """

    input_shape = (eeg_data.shape[1], eeg_data.shape[2])
    cnn_model = build_spatial_cnn(input_shape)

    spatial_features = cnn_model.predict(eeg_data, batch_size=32)

    return spatial_features


# --------------------------------------------------
# EXECUTION & VERIFICATION
# --------------------------------------------------
if __name__ == "__main__":
    from module1_data_loading import load_deap_dataset
    from module2_preprocessing import preprocess_eeg

    print("Loading EEG data...")
    eeg_data, labels, subjects = load_deap_dataset("../data/raw")

    print("Preprocessing EEG data...")
    eeg_preprocessed = preprocess_eeg(eeg_data)

    print("Extracting spatial features using CNN...")
    spatial_features = extract_spatial_features(eeg_preprocessed)

    print("\nMODULE 3 EXECUTION CONFIRMED")
    print("Input EEG shape :", eeg_preprocessed.shape)
    print("Output feature shape :", spatial_features.shape)
