
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from preprocess import clean_text


# 1. Load dataset
df = pd.read_csv("data/movie_reviews.csv")

# 2. Clean review text
df["cleaned_review"] = df["review"].apply(clean_text)

# 3. Separate input and output
X = df["cleaned_review"]
y = df["sentiment"]

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Create Machine Learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# 6. Train model
print("Training the sentiment model...")

model.fit(X_train, y_train)

print("Model training completed!")

# 7. Make predictions
y_pred = model.predict(X_test)

# 8. Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\n----- MODEL EVALUATION -----")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 9. Save trained model
Path("model").mkdir(exist_ok=True)

joblib.dump(model, "model/sentiment_model.pkl")

print("\nModel saved successfully!")
print("Location: model/sentiment_model.pkl")
