
import os

from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import text_to_word_sequence


# ==========================================
# 1. Configuration
# ==========================================

MAX_FEATURES = 10000
MAX_LEN = 500

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "imdb_sentiment_rnn.keras"
)


# ==========================================
# 2. Load IMDB Word Index
# ==========================================

print("Loading IMDB word index...")

word_index = imdb.get_word_index()

print("Word index loaded successfully!")


# ==========================================
# 3. Preprocess User Review
# ==========================================

def preprocess_review(review):

    if not isinstance(review, str) or not review.strip():
        raise ValueError("Please enter a valid movie review.")

    words = text_to_word_sequence(review)

    # 1 is the reserved start token
    sequence = [1]

    for word in words:

        index = word_index.get(word)

        if index is None:
            sequence.append(2)

        else:
            index = index + 3

            if index >= MAX_FEATURES:
                sequence.append(2)
            else:
                sequence.append(index)

    padded_review = pad_sequences(
        [sequence],
        maxlen=MAX_LEN,
        padding="pre",
        truncating="pre"
    )

    return padded_review


# ==========================================
# 4. Predict Sentiment
# ==========================================

def predict_sentiment(review, model):

    processed_review = preprocess_review(review)

    prediction = model.predict(
        processed_review,
        verbose=0
    )[0][0]

    sentiment = "Positive" if prediction >= 0.5 else "Negative"

    score = prediction if prediction >= 0.5 else 1 - prediction

    return sentiment, float(score)


# ==========================================
# 5. Run Prediction
# ==========================================

if __name__ == "__main__":

    print("\nLoading trained Simple RNN model...")

    model = load_model(MODEL_PATH)

    print("Model loaded successfully!")

    print("\n" + "=" * 45)
    print("IMDB MOVIE REVIEW SENTIMENT PREDICTION")
    print("=" * 45)

    review = input("\nEnter your movie review: ")

    try:

        sentiment, score = predict_sentiment(review, model)

        print("\nPrediction Result")
        print("-" * 30)

        print("Sentiment:", sentiment)
        print(f"Model score: {score * 100:.2f}%")

    except ValueError as error:

        print("\nError:", error)
