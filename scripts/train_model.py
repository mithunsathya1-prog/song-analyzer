from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
from feature_extraction import prepare_dataset

# Paths
DATA_DIR = 'data'
MODEL_PATH = 'models/song_analyzer_model.pkl'
os.makedirs('models', exist_ok=True)

# Prepare dataset
print("Extracting features, please wait...")
X, y = prepare_dataset(DATA_DIR)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest Classifier
print("Training model...")
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Evaluate
y_pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# Save model
joblib.dump(clf, MODEL_PATH)
print(f"Model saved at {MODEL_PATH}")
