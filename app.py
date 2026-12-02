from flask import Flask, render_template, request
import numpy as np
import pickle
import os

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Load trained models
rnn_model = load_model(os.path.join(MODEL_DIR, "rnn.keras"))

lstm_model = load_model(os.path.join(MODEL_DIR, "lstm.keras"))

# Load tokenizer and accuracy
with open(os.path.join(MODEL_DIR,"data.pkl"), "rb") as file:
    data = pickle.load(file)

tokenizer = data["tokenizer"]
max_length = data["max_length"]

rnn_accuracy = round(data["rnn_accuracy"], 2)
lstm_accuracy = round(data["lstm_accuracy"], 2)

# Predict the next word
def prepare_sequence(sentence):

    # Convert input sentence into numbers
    sequence = tokenizer.texts_to_sequences([sentence])[0]

    # Match model input length
    sequence = pad_sequences(
        [sequence],
        maxlen=max_length - 1,
        padding="pre",
        truncating="pre"
    )

    return sequence

    # Fast next-word prediction
def predict_next_word(model, sequence):

    # Direct model call instead of model.predict()
    prediction = model(sequence, training=False)

    prediction = prediction.numpy()[0]

    word_id = int(np.argmax(prediction))

    next_word = tokenizer.index_word.get(
        word_id,
        "Unknown"
    )

    return next_word


# Warm-up models during startup
dummy_input = np.zeros(
    (1, max_length - 1),
    dtype=np.int32
)

rnn_model(dummy_input, training=False)
lstm_model(dummy_input, training=False)

@app.route("/", methods=["GET", "POST"])
def home():

    rnn_word = None
    lstm_word = None
    sentence = ""

    if request.method == "POST":

        sentence = request.form.get("sentence", "")

        if sentence.strip():

            sequence = prepare_sequence(sentence)

            rnn_word = predict_next_word(
                rnn_model,
                sequence
            )

            lstm_word = predict_next_word(
                lstm_model,
                sequence
            )

    return render_template(
        "index.html",
        sentence=sentence,
        rnn_word=rnn_word,
        lstm_word=lstm_word,
        rnn_accuracy=rnn_accuracy,
        lstm_accuracy=lstm_accuracy
    )

if __name__ == "__main__":
    app.run(debug=False)