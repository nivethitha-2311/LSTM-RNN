import numpy as np
import pickle
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
import os

# Small sample dataset
sentences = [
    "i love python programming",
    "i love machine learning",
    "i love deep learning",
    "i love data science",
    "python is a programming language",
    "python is easy to learn",
    "machine learning is interesting",
    "deep learning is powerful",
    "data science is interesting",
    "artificial intelligence is powerful",
    "i am learning python",
    "i am learning machine learning",
    "i am learning deep learning",
    "python is used for data science",
    "machine learning uses data",
    "deep learning uses neural networks",
    "i want to learn python",
    "i want to learn data science",
    "i want to learn artificial intelligence",
    "neural networks are used in deep learning"
]

# Repeat sentences to create more training examples.
# Note: Repetition does not add new information.
sentences = sentences * 20

# Convert words into numbers
tokenizer = Tokenizer()
tokenizer.fit_on_texts(sentences)

vocab_size = len(tokenizer.word_index) + 1

# Create input sequences
sequences = []

for sentence in sentences:
    tokens = tokenizer.texts_to_sequences([sentence])[0]
    print('Actual token')
    print(tokenizer.texts_to_sequences([sentence])[0])

    for i in range(1, len(tokens)):
        print(f"TOKEN {i}", tokens[:i + 1])
        '''
        "i love python programming"
        []
        
        '''
        sequences.append(tokens[:i + 1])

print('Whole sequence:')
print(sequences)

# Make all sequences the same length
max_length = max(len(seq) for seq in sequences)

sequences = pad_sequences(
    sequences,
    maxlen=max_length,
    padding="pre"
)

# X = input words
# y = next word
'''

word = [i, love, python]

padding sequence output = [[ 0  0  0  2  7  4]]

sequences[:, :-1] -> gives ->  [ 0  0  0  2  7] 
sequences[:, -1] -> gives [4]
'''
X = sequences[:, :-1]
y = sequences[:, -1]

print('Input:')
print(X)

print('Output:')
print(y)

# Split dataset (same split for both models)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Simple RNN model
rnn_model = Sequential([
    Embedding(vocab_size, 16),
    SimpleRNN(32),
    Dense(vocab_size, activation="softmax")
])

# LSTM model
lstm_model = Sequential([
    Embedding(vocab_size, 16),
    LSTM(32),
    Dense(vocab_size, activation="softmax")
])

# Compile both models
for model in [rnn_model, lstm_model]:
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

# Train RNN
print("Training RNN...")
rnn_model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=16,
    verbose=1
)

# Train LSTM
print("Training LSTM...")
lstm_model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=16,
    verbose=1
)

# Evaluate both models
rnn_train_loss, rnn_train_acc = rnn_model.evaluate(
    X_train, y_train, verbose=0
)

lstm_train_loss, lstm_train_acc = lstm_model.evaluate(
    X_train, y_train, verbose=0
)

rnn_loss, rnn_acc = rnn_model.evaluate(
    X_test, y_test, verbose=0
)

lstm_loss, lstm_acc = lstm_model.evaluate(
    X_test, y_test, verbose=0
)

print("RNN Training Accuracy:", round(rnn_train_acc * 100, 2))
print("LSTM Training Accuracy:", round(lstm_train_acc * 100, 2))
print("RNN Test Accuracy:", round(rnn_acc * 100, 2))
print("LSTM Test Accuracy:", round(lstm_acc * 100, 2))

# Save models
os.makedirs("models", exist_ok=True)

rnn_model.save("models/rnn.keras")
lstm_model.save("models/lstm.keras")

# Save tokenizer and accuracy
# .pkl Save Python objects using Pickle
with open("models/data.pkl", "wb") as file:
    pickle.dump({
        "tokenizer": tokenizer,
        "max_length": max_length,
        "rnn_accuracy": rnn_acc * 100,
        "lstm_accuracy": lstm_acc * 100,
        "rnn_train_accuracy": rnn_train_acc * 100,
        "lstm_train_accuracy": lstm_train_acc * 100
    }, file)

print("Models saved successfully!")