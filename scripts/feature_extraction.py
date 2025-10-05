import librosa
import numpy as np
import os

def extract_features(file_path):
    """
    Extracts audio features: MFCC, Chroma, Spectral Contrast, Zero-Crossing Rate
    """
    y, sr = librosa.load(file_path, duration=30)
    
    # Extract features
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    
    # Combine all features into a single vector
    features = np.concatenate([
        np.mean(mfccs.T, axis=0),
        np.mean(chroma.T, axis=0),
        np.mean(spectral_contrast.T, axis=0),
        np.mean(zcr.T, axis=0)
    ])
    return features

def prepare_dataset(data_dir):
    """
    Loops through all genres and files in data_dir, extracts features, returns X and y
    """
    genres = os.listdir(data_dir)
    dataset, labels = [], []

    for genre in genres:
        genre_dir = os.path.join(data_dir, genre)
        for file in os.listdir(genre_dir):
            file_path = os.path.join(genre_dir, file)
            try:
                features = extract_features(file_path)
                dataset.append(features)
                labels.append(genre)
            except Exception as e:
                print(f"Error processing {file_path}: {e}")

    return np.array(dataset), np.array(labels)
