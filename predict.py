
import joblib

from preprocess import clean_text


# Load the trained model
model = joblib.load("model/sentiment_model.pkl")


def predict_sentiment(review):
    """
    Predict sentiment of a movie review.
    """

    # Clean the review
    cleaned_review = clean_text(review)

    # Predict sentiment
    prediction = model.predict([cleaned_review])[0]

    # Get prediction probabilities
    probabilities = model.predict_proba([cleaned_review])[0]

    # Get class names
    classes = model.classes_

    # Find probability of predicted class
    predicted_index = list(classes).index(prediction)

    confidence = probabilities[predicted_index] * 100

    return prediction, confidence


# Test reviews
reviews = [
    "This movie was amazing and wonderful.",
    "The movie was terrible and boring.",
    "The acting was excellent and the story was fantastic.",
    "I hated this movie because it was disappointing."
]


# Make predictions
for review in reviews:

    sentiment, confidence = predict_sentiment(review)

    print("\nReview:", review)
    print("Predicted Sentiment:", sentiment)
    print("Model Confidence:", round(confidence, 2), "%")
