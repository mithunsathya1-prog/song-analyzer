import os
import joblib
import pandas as pd
from feature_extraction import extract_features

# Load the trained model
MODEL_PATH = 'models/song_analyzer_model.pkl'
model = joblib.load(MODEL_PATH)

def predict_genre(file_path):
    """Predict the genre of a single song file."""
    features = extract_features(file_path).reshape(1, -1)
    genre = model.predict(features)[0]
    return genre

if __name__ == "__main__":
    data_dir = input("Enter the main data folder path (e.g., data/): ")

    if not os.path.exists(data_dir):
        print("Folder does not exist!")
        exit()

    results = []

    # Loop through each genre folder
    for genre_folder in os.listdir(data_dir):
        genre_path = os.path.join(data_dir, genre_folder)
        if os.path.isdir(genre_path):
            # Loop through each file in the genre folder
            for file in os.listdir(genre_path):
                if file.endswith(".mp3") or file.endswith(".wav"):
                    file_path = os.path.join(genre_path, file)
                    try:
                        predicted_genre = predict_genre(file_path)
                        results.append([file, predicted_genre])
                        print(f"{file} -> Predicted Genre: {predicted_genre}")
                    except Exception as e:
                        print(f"Error predicting {file}: {e}")

    # Save results to CSV
    results_df = pd.DataFrame(results, columns=["filename", "predicted_genre"])
    results_df.to_csv("predictions.csv", index=False)
    print("\nAll predictions saved to predictions.csv")
