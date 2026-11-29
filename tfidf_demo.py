
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from preprocess import clean_text


# Load dataset
df = pd.read_csv("data/movie_reviews.csv")

# Clean review text
df["cleaned_review"] = df["review"].apply(clean_text)

# Separate input and output
X = df["cleaned_review"]
y = df["sentiment"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer()

# Learn vocabulary and convert training reviews into numbers
X_train_tfidf = vectorizer.fit_transform(X_train)

# Convert testing reviews using the same vocabulary
X_test_tfidf = vectorizer.transform(X_test)

# Display results
print("----- TF-IDF RESULTS -----")

print("\nTraining reviews:", len(X_train))
print("Testing reviews:", len(X_test))

print("\nTraining feature matrix shape:")
print(X_train_tfidf.shape)

print("\nTesting feature matrix shape:")
print(X_test_tfidf.shape)

# Display some vocabulary words
print("\nFirst 20 vocabulary words:")
print(vectorizer.get_feature_names_out()[:20])

# Display numerical values for first review
print("\nTF-IDF values for first training review:")
print(X_train_tfidf[0].toarray())

# Display words and their TF-IDF scores
feature_names = vectorizer.get_feature_names_out()
review_values = X_train_tfidf[0].toarray()[0]

print("\nWords and their TF-IDF scores:")

for word, score in zip(feature_names, review_values):
    if score > 0:
        print(word, ":", round(score, 3))
