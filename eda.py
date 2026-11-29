
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from pathlib import Path

from preprocess import clean_text


# Load dataset
data_path = Path("data/movie_reviews.csv")
df = pd.read_csv(data_path)

print("----- DATASET INFORMATION -----")

# Display first 5 rows
print("\nFirst 5 reviews:")
print(df.head())

# Dataset shape
print("\nDataset shape:")
print(df.shape)

# Column information
print("\nDataset information:")
df.info()

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())


# Sentiment distribution
print("\n----- SENTIMENT DISTRIBUTION -----")

sentiment_counts = df["sentiment"].value_counts()

print(sentiment_counts)


# Plot sentiment distribution
sentiment_counts.plot(
    kind="bar",
    title="Movie Review Sentiment Distribution",
    xlabel="Sentiment",
    ylabel="Number of Reviews"
)

plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# Calculate review length
df["review_length"] = df["review"].apply(
    lambda text: len(clean_text(text).split())
)

print("\n----- REVIEW LENGTH -----")

print(df["review_length"].describe())


# Plot review length distribution
df["review_length"].plot(
    kind="hist",
    bins=10,
    title="Movie Review Length Distribution",
    xlabel="Number of Words",
    ylabel="Number of Reviews"
)

plt.tight_layout()
plt.show()


# Find common words
print("\n----- MOST COMMON WORDS -----")

positive_reviews = df[df["sentiment"] == "positive"]["review"]
negative_reviews = df[df["sentiment"] == "negative"]["review"]

positive_words = []

for review in positive_reviews:
    cleaned = clean_text(review)
    positive_words.extend(cleaned.split())

negative_words = []

for review in negative_reviews:
    cleaned = clean_text(review)
    negative_words.extend(cleaned.split())


print("\nMost common positive words:")
print(Counter(positive_words).most_common(10))

print("\nMost common negative words:")
print(Counter(negative_words).most_common(10))
