
import streamlit as st
import joblib

from pathlib import Path
from preprocess import clean_text


# Configure Streamlit page
st.set_page_config(
    page_title="Movie Review Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)


# Load trained model
model_path = Path("model/sentiment_model.pkl")

if not model_path.exists():
    st.error("Trained model not found. Please run train_model.py first.")
    st.stop()

model = joblib.load(model_path)


# Application title
st.title("🎬 Movie Review Sentiment Analyzer")

st.write(
    "Enter a movie review below and our Machine Learning "
    "model will predict whether it is Positive or Negative."
)


# User input
review = st.text_area(
    "Enter your movie review:",
    placeholder="Example: This movie was amazing and wonderful!",
    height=150
)


# Analyze button
if st.button("Analyze Sentiment", type="primary"):

    if not review.strip():
        st.warning("Please enter a movie review.")

    else:

        # Preprocess review
        cleaned_review = clean_text(review)

        # Predict sentiment
        prediction = model.predict([cleaned_review])[0]

        # Get prediction probabilities
        probabilities = model.predict_proba([cleaned_review])[0]

        classes = model.classes_

        # Get probability of predicted sentiment
        predicted_index = list(classes).index(prediction)

        confidence = probabilities[predicted_index] * 100

        # Display result
        st.subheader("Prediction Result")

        if prediction == "positive":
            st.success("Positive Review 😊")
        else:
            st.error("Negative Review 😞")

        st.write(
            f"Predicted probability: {confidence:.2f}%"
        )

        # Display probabilities for both classes
        st.subheader("Sentiment Probabilities")

        for sentiment, probability in zip(classes, probabilities):

            percentage = probability * 100

            st.write(
                f"{sentiment.capitalize()}: {percentage:.2f}%"
            )

            st.progress(float(probability))


# Footer
st.divider()

st.caption(
    "Built with Python, NLP, TF-IDF, "
    "Logistic Regression, and Streamlit."
)
