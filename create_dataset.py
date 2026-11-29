
import pandas as pd
from pathlib import Path

# Positive movie reviews
positive_reviews = [
    "This movie was absolutely wonderful.",
    "The acting was excellent and the story was amazing.",
    "I really enjoyed watching this movie.",
    "The film was entertaining and beautifully directed.",
    "The actors delivered outstanding performances.",
    "This was one of the best movies I have ever seen.",
    "The story was emotional and inspiring.",
    "The movie was fantastic from beginning to end.",
    "I loved every moment of this film.",
    "The screenplay was brilliant and engaging.",
    "The movie had excellent music and visuals.",
    "The director did a wonderful job.",
    "This film was full of exciting moments.",
    "The characters were interesting and realistic.",
    "The movie was funny and enjoyable.",
    "The performances were impressive.",
    "This film exceeded my expectations.",
    "The story was creative and original.",
    "I would definitely recommend this movie.",
    "The movie was a masterpiece.",
    "The film was touching and memorable.",
    "The cinematography was beautiful.",
    "The movie kept me entertained throughout.",
    "The ending was perfect.",
    "This was an excellent film.",
    "The movie was enjoyable and well made.",
    "The actors had amazing chemistry.",
    "The film was exciting and emotional.",
    "I loved the direction and screenplay.",
    "This movie deserves a high rating.",
    "The story was engaging and meaningful.",
    "The movie was impressive and entertaining.",
    "The film was a delightful experience.",
    "The acting was natural and convincing.",
    "The movie was truly exceptional.",
    "The film had a wonderful atmosphere.",
    "The story was beautifully presented.",
    "This movie was worth watching.",
    "The film was clever and entertaining.",
    "I had a great time watching this movie.",
    "The movie was heartwarming.",
    "The characters were well developed.",
    "The film was visually stunning.",
    "The movie was full of great performances.",
    "The story was powerful and inspiring.",
    "This film was amazing.",
    "The movie was engaging and enjoyable.",
    "The film was perfectly executed.",
    "I really loved this movie.",
    "This was a brilliant cinematic experience."
]

# Negative movie reviews
negative_reviews = [
    "This movie was absolutely terrible.",
    "The acting was poor and the story was boring.",
    "I really disliked watching this movie.",
    "The film was dull and badly directed.",
    "The actors delivered disappointing performances.",
    "This was one of the worst movies I have seen.",
    "The story was confusing and pointless.",
    "The movie was boring from beginning to end.",
    "I hated every moment of this film.",
    "The screenplay was weak and uninteresting.",
    "The movie had terrible music and visuals.",
    "The director did a very poor job.",
    "This film was full of boring moments.",
    "The characters were unrealistic and annoying.",
    "The movie was not funny or enjoyable.",
    "The performances were disappointing.",
    "This film failed to meet my expectations.",
    "The story was predictable and unoriginal.",
    "I would not recommend this movie.",
    "The movie was a complete disaster.",
    "The film was dull and forgettable.",
    "The cinematography was disappointing.",
    "The movie failed to entertain me.",
    "The ending was awful.",
    "This was a terrible film.",
    "The movie was poorly made.",
    "The actors had no chemistry.",
    "The film was boring and emotionless.",
    "I disliked the direction and screenplay.",
    "This movie deserves a low rating.",
    "The story was boring and meaningless.",
    "The movie was disappointing and dull.",
    "The film was a waste of time.",
    "The acting was unnatural and unconvincing.",
    "The movie was truly awful.",
    "The film had a terrible atmosphere.",
    "The story was badly presented.",
    "This movie was not worth watching.",
    "The film was predictable and boring.",
    "I had a terrible time watching this movie.",
    "The movie was frustrating.",
    "The characters were poorly developed.",
    "The film was visually disappointing.",
    "The movie had very weak performances.",
    "The story was confusing and disappointing.",
    "This film was horrible.",
    "The movie was boring and unpleasant.",
    "The film was poorly executed.",
    "I really hated this movie.",
    "This was a disappointing cinematic experience."
]

# Create dataset
data = []

for review in positive_reviews:
    data.append({
        "review": review,
        "sentiment": "positive"
    })

for review in negative_reviews:
    data.append({
        "review": review,
        "sentiment": "negative"
    })

# Convert to DataFrame
df = pd.DataFrame(data)

# Create data folder if it does not exist
Path("data").mkdir(exist_ok=True)

# Save dataset
df.to_csv("data/movie_reviews.csv", index=False)

print("Dataset created successfully!")
print("Total reviews:", len(df))
print(df["sentiment"].value_counts())
