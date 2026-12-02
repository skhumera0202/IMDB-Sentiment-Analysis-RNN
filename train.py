
import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping

from src.model import create_model


# ==========================================
# 1. Configuration
# ==========================================

MAX_FEATURES = 10000
MAX_LEN = 500
EPOCHS = 10
BATCH_SIZE = 32


# ==========================================
# 2. Load IMDB Dataset
# ==========================================

print("\nLoading IMDB Dataset...")

(X_train, y_train), (X_test, y_test) = imdb.load_data(
    num_words=MAX_FEATURES
)

print("\nDataset loaded successfully!")

print("\nDataset Information")
print("Training reviews:", X_train.shape)
print("Training labels:", y_train.shape)
print("Testing reviews:", X_test.shape)
print("Testing labels:", y_test.shape)


# ==========================================
# 3. Decode First Review
# ==========================================

word_index = imdb.get_word_index()

reverse_word_index = {
    value: key for key, value in word_index.items()
}

decoded_review = " ".join(
    reverse_word_index.get(i - 3, "?")
    for i in X_train[0]
)

print("\nFirst Review:")
print(decoded_review)

print("\nFirst Review Sentiment:",
      "Positive" if y_train[0] == 1 else "Negative")


# ==========================================
# 4. Padding Sequences
# ==========================================

print("\nPadding sequences...")

X_train = pad_sequences(
    X_train,
    maxlen=MAX_LEN,
    padding="pre",
    truncating="pre"
)

X_test = pad_sequences(
    X_test,
    maxlen=MAX_LEN,
    padding="pre",
    truncating="pre"
)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)


# ==========================================
# 5. Create Simple RNN Model
# ==========================================

print("\nCreating Simple RNN Model...")

model = create_model(
    max_features=MAX_FEATURES,
    max_len=MAX_LEN
)

model.summary()


# ==========================================
# 6. Configure Early Stopping
# ==========================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)

print("\nEarly stopping configured successfully!")


# ==========================================
# 7. Train Model
# ==========================================

print("\nStarting Model Training...")

history = model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=1
)

print("\nModel Training Completed!")


# ==========================================
# 8. Evaluate Model
# ==========================================

print("\nEvaluating Model on Test Dataset...")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\nTest Results")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Accuracy Percentage: {test_accuracy * 100:.2f}%")


# ==========================================
# 9. Save Trained Model
# ==========================================

os.makedirs("models", exist_ok=True)

model_path = "models/imdb_sentiment_rnn.keras"

model.save(model_path)

print("\nModel saved successfully!")
print("Saved location:", model_path)


# ==========================================
# 10. Training Pipeline Completed
# ==========================================

print("\n" + "=" * 50)
print("IMDB SENTIMENT ANALYSIS - PIPELINE COMPLETED")
print("=" * 50)
