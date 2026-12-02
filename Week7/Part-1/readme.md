# IMDB Sentiment Analysis with Bidirectional LSTM

## Overview & Aim

The goal of this project is to build, train, and evaluate a deep learning model for **binary sentiment classification** of movie reviews (positive vs. negative) using TensorFlow and Keras.

Running in a Google Colab environment, this notebook demonstrates the end-to-end Natural Language Processing (NLP) workflow: loading integer-encoded text, padding sequences to a uniform length, learning dense **word embeddings**, summarizing each review with a **Bidirectional LSTM**, and classifying sentiment using a **sigmoid** output layer.

## Prerequisites & Setup Guide

This notebook is designed to run in **Google Colab** (with GPU acceleration such as a T4 GPU), though it can also be executed locally in Jupyter Notebook. An internet connection is required once to download the IMDB dataset and word index.

**Dependencies:**
* **TensorFlow / Keras:** For loading the IMDB dataset, padding sequences, and building/training the neural network.
* **NumPy:** For numerical operations and array handling.
* **scikit-learn:** For splitting the training data into training and validation sets (`train_test_split`).
* **Matplotlib:** For visualizing training and validation loss/accuracy curves.

If running locally, install the required packages via `pip`:
```bash
pip install tensorflow numpy scikit-learn matplotlib
```

## Dataset & Preprocessing

This project uses the **IMDB Movie Reviews** dataset loaded via `tensorflow.keras.datasets.imdb`, where reviews are pre-encoded as sequences of integer word indices.

* **Vocabulary Size (`num_words`):** Configured to keep the top `100,000` most frequent words.
* **Sequence Padding (`maxlen`):** Every review is padded or truncated to a fixed length of `200` tokens using `pad_sequences`, ensuring uniform tensor shapes for mini-batch GPU processing.
* **Data Split:** 20% of the training data is held out for validation (`test_size=0.2`, `random_state=42`), resulting in:
  * **Training set (`X_train`):** 20,000 reviews `(20000, 200)`
  * **Validation set (`X_val`):** 5,000 reviews `(5000, 200)`
  * **Test set (`X_test`):** 25,000 reviews `(25000, 200)`
* **Labels:** Binary integer labels (`0` for negative, `1` for positive).

## Network Architecture

The model is built using the Keras `Sequential` API with a total of **25,764,481** trainable parameters:

* **Input Layer:** Accepts padded integer sequences of shape `(200,)`.
* **Embedding Layer:** Maps each word index in the `100,000`-word vocabulary to a dense `256`-dimensional vector (`output_shape: (None, 200, 256)`). This layer captures semantic relationships between words and accounts for `25,600,000` parameters.
* **Bidirectional LSTM Layer:** 64 LSTM units processing the sequence in both forward and backward directions with `return_sequences=False`, outputting a single `128`-dimensional summary vector representing the entire review (`164,352` parameters).
* **Dropout Layer:** `Dropout(0.5)` randomly deactivates 50% of neurons during training to act as a regularizer and mitigate overfitting.
* **Dense (Output) Layer:** A single neuron with **Sigmoid** activation (`129` parameters) that outputs a probability $p \in [0, 1]$ indicating the likelihood of a positive review.

## Training & Inference Workflow

1. **Compilation & Training:** The model is compiled with the **Adam** optimizer, **Binary Crossentropy** loss, and **Accuracy** as the evaluation metric. It trains for `5` epochs with a `batch_size` of `64`, validating against `(X_val, y_val)` after each epoch.
2. **Evaluation & Visualization:** The trained model is evaluated on the 25,000-review test set, and side-by-side Matplotlib plots display Training vs. Validation Loss and Accuracy over the 5 epochs.
3. **Custom Text Prediction:** The `predict_sentiment` function takes any raw text string, maps words to indices using `imdb.get_word_index()` with an offset of `+3` (since indices `0–2` are reserved for padding, start, and unknown tokens), pads the sequence to `200` tokens, and classifies the review as `"Positive"` if the predicted probability $p \ge 0.5$ or `"Negative"` otherwise.

## Expected Outcome

Upon running all cells in the notebook, you can expect:

1. **Data Verification:** Console output confirming the shapes `(20000, 200)`, `(5000, 200)`, and `(25000, 200)` along with assertion checks passing.
2. **Training & Evaluation Metrics:** Training accuracy climbs rapidly to **~98.6%**, while validation accuracy peaks around **~87.2%**. On the unseen test set, the model achieves **~84.78% accuracy**.
3. **Training History Plots:** Side-by-side Matplotlib graphs showing Loss and Accuracy curves. Validation loss begins rising after epoch 2, illustrating classic overfitting on text data.
4. **Custom Predictions:** Sample movie reviews are accurately classified in the console output:
   * `"this film was absolutely wonderful and moving"` $\rightarrow$ **Positive**
   * `"a boring dull waste of time"` $\rightarrow$ **Negative**