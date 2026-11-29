
from preprocess import clean_text

review = "THIS movie was AMAZING!!! I really loved it."

cleaned_review = clean_text(review)

print("Original Review:")
print(review)

print("\nCleaned Review:")
print(cleaned_review)
