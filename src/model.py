
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, SimpleRNN, Dense


def create_model(max_features=10000, max_len=500):

    model = Sequential([
        Input(shape=(max_len,)),

        Embedding(
            input_dim=max_features,
            output_dim=128
        ),

        SimpleRNN(
            128,
            activation="relu"
        ),

        Dense(
            1,
            activation="sigmoid"
        )
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    model = create_model()

    model.summary()
