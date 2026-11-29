
# Movie Review Sentiment Analyzer

A beginner-friendly Natural Language Processing (NLP) and Machine Learning project that predicts whether a movie review expresses positive or negative sentiment.

## Features

- Movie review sentiment classification
- Text preprocessing
- TF-IDF text feature extraction
- Logistic Regression classification
- Prediction probability display
- Interactive Streamlit web application
- Self-created labeled dataset

## Technologies Used

- Python
- Pandas
- NLTK
- Scikit-learn
- TF-IDF
- Logistic Regression
- Streamlit
- Joblib
- Matplotlib

## Project Structure

movie-review-sentiment-analyzer/
├── data/
│   └── movie_reviews.csv
├── model/
│   └── sentiment_model.pkl
├── app.py
├── preprocess.py
├── train_model.py
├── predict.py
├── create_dataset.py
├── eda.py
├── tfidf_demo.py
├── requirements.txt
└── README.md

## How to Run

1. Clone the repository.

2. Install the required libraries:

   python -m pip install -r requirements.txt

3. Create the dataset:

   python create_dataset.py

4. Train the model:

   python train_model.py

5. Start the Streamlit application:

   python -m streamlit run app.py

6. Open the local URL displayed in the terminal.

## How It Works

1. Movie reviews are collected in a CSV dataset.
2. Text preprocessing cleans the reviews.
3. TF-IDF converts text into numerical features.
4. Logistic Regression learns sentiment patterns.
5. The trained model predicts sentiment for new reviews.
6. Streamlit displays the prediction.

## Dataset

This project uses a manually created dataset containing 100 sample movie reviews:

- 50 positive reviews
- 50 negative reviews

## Limitations

The dataset is small and manually created for educational purposes. The model may not generalize well to real-world movie reviews, sarcasm, or complex language.

## Learning Outcomes

- Understanding basic NLP concepts
- Text preprocessing
- TF-IDF feature extraction
- Machine Learning classification
- Model evaluation
- Model saving and loading
- Building a Streamlit application

## Author

Your Name
