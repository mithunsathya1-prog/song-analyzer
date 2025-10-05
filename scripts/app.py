import streamlit as st
from predict import predict_genre  # Make sure your predict.py is in the same folder
from pydub import AudioSegment
import tempfile
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(page_title="Song Analyzer", layout="wide")
st.title("🎵 Song Analyzer")
st.write("Upload a song, detect genre, adjust pitch/speed, detect key/time signature, and view waveform!")

# Upload song
uploaded_file = st.file_uploader("Choose a song file (MP3 or WAV)", type=["mp3", "wav"])

if uploaded_file:
    # Save uploaded file temporarily
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    temp_file.write(uploaded_file.read())
    temp_path = temp_file.name

    # Load audio using librosa
    y, sr = librosa.load(temp_path, sr=None)
    duration = librosa.get_duration(y=y, sr=sr)

    # Display song info
    st.subheader("Song Details")
    st.write(f"**File Name:** {uploaded_file.name}")
    st.write(f"**Duration:** {duration:.2f} seconds")
    st.write(f"**Sample Rate:** {sr} Hz")

    # Predict genre
    genre = predict_genre(temp_path)
    st.subheader("Predicted Genre")
    st.success(f"🎶 {genre}")

    # Play original audio
    st.subheader("Original Audio")
    st.audio(temp_path)

    # --- Pitch & Speed Adjustment ---
    st.subheader("Adjust Playback")
    col1, col2 = st.columns(2)
    speed = col1.slider("Speed (0.5x to 2.0x)", 0.5, 2.0, 1.0, 0.1)
    pitch_semitones = col2.slider("Pitch Adjustment (semitones)", -12, 12, 0, 1)

    audio = AudioSegment.from_file(temp_path)
    # Speed adjustment
    audio_speed = audio._spawn(audio.raw_data, overrides={"frame_rate": int(audio.frame_rate * speed)}).set_frame_rate(audio.frame_rate)
    # Pitch adjustment
    new_frame_rate = int(audio_speed.frame_rate * (2.0 ** (pitch_semitones / 12.0)))
    audio_adjusted = audio_speed._spawn(audio_speed.raw_data, overrides={"frame_rate": new_frame_rate}).set_frame_rate(audio.frame_rate)

    # Export adjusted audio
    temp_adjusted = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    audio_adjusted.export(temp_adjusted.name, format="mp3")

    # Play adjusted audio
    st.subheader("Adjusted Audio")
    st.audio(temp_adjusted.name)

    # --- Key Signature Detection ---
    st.subheader("Key Signature")
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)
    note_names = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
    key = note_names[np.argmax(chroma_mean)]
    st.write(f"**Detected Key:** {key}")

    # --- Time Signature Approximation ---
    st.subheader("Time Signature (Approximation)")
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    num_beats = len(beats)
    if num_beats > 1:
        if num_beats % 4 == 0:
            ts = "4/4"
        elif num_beats % 3 == 0:
            ts = "3/4"
        elif num_beats % 6 == 0:
            ts = "6/8"
        else:
            ts = "Unknown / Complex"
    else:
        ts = "Unknown"
    st.write(f"**Estimated Time Signature:** {ts}")

    # --- Waveform Visualization ---
    st.subheader("Waveform")
    fig, ax = plt.subplots(figsize=(12, 4))
    librosa.display.waveshow(y, sr=sr, ax=ax)
    ax.set(title="Waveform", xlabel="Time (s)", ylabel="Amplitude")
    st.pyplot(fig)
