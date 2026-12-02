# Reuters Topic Classification with Bidirectional LSTM

## Overview & Aim

The goal of this project is to build, train, and evaluate a deep learning model for **multi-class text classification**—categorizing Reuters newswire articles into **46 distinct topics** using TensorFlow and Keras.

Running in a Google Colab environment, this notebook demonstrates how a reusable sequence-modeling backbone (**Embedding $\rightarrow$ Bidirectional LSTM**) can be adapted from binary classification to multi-class classification by updating the final output head (`Dense(46, activation='softmax')`) and loss function (`sparse_categorical_crossentropy`).

## Prerequisites & Setup Guide

This notebook is designed to run in **Google Colab** (with GPU acceleration such as a T4 GPU), though it can also be executed locally in Jupyter Notebook. An internet connection is required once to download the Reuters dataset.

**Dependencies:**

* **TensorFlow / Keras:** For loading the Reuters dataset, padding sequences, and building/training the neural network.
* **NumPy:** For numerical operations and extracting predicted class indices (`np.argmax`).
* **Matplotlib:** For plotting training and validation loss/accuracy curves.

If running locally, install the required packages via `pip`:

```bash
pip install tensorflow numpy matplotlib
```

## Dataset & Preprocessing

This project uses the **Reuters Newswire** dataset loaded directly via `tensorflow.keras.datasets.reuters`, where articles are pre-encoded as sequences of integer word indices.

* **Vocabulary Size (`num_words`):** Keeps the top `10,000` most frequent words.
* **Sequence Padding (`maxlen`):** Every newswire is padded or truncated to a uniform length of `200` tokens using `pad_sequences`.
* **Data Split:** Loaded with a built-in `test_split=0.2`, yielding `8,982` training samples of shape `(8982, 200)`. During training, an additional 20% of the training data is held out for validation (`validation_split=0.2`).
* **Labels:** `46` topic classes represented as raw integers (`0` through `45`).

## Network Architecture

The model is constructed using the Keras `Sequential` API with a total of **2,730,286** trainable parameters:

* **Input Layer:** Accepts padded integer sequences of shape `(200,)`.
* **Embedding Layer:** Maps each word index in the `10,000`-word vocabulary to a dense `256`-dimensional vector (`output_shape: (None, 200, 256)`), accounting for `2,560,000` parameters.
* **Bidirectional LSTM Layer:** 64 LSTM units processing the sequence both forward and backward with `return_sequences=False`, outputting a single `128`-dimensional summary vector (`164,352` parameters).
* **Dropout Layer:** `Dropout(0.5)` randomly deactivates 50% of neurons during training to reduce overfitting.
* **Dense (Output) Layer:** `46` neurons (one per topic class) with **Softmax** activation (`5,934` parameters), outputting a probability distribution across all 46 topics.

## Training & Inference Workflow

1. **Compilation & Training:** The model is compiled with the **Adam** optimizer, **Sparse Categorical Crossentropy** loss (ideal for integer-encoded multi-class labels without manual one-hot encoding), and **Accuracy** as the metric. It trains for `10` epochs with a `batch_size` of `64` and `validation_split=0.2`.
2. **Evaluation & Visualization:** The trained model is evaluated on the held-out test set, and side-by-side Matplotlib plots display Training vs. Validation Loss and Accuracy over the 10 epochs.
3. **Prediction Inspection:** The model predicts topic probability distributions for the first 5 test articles (`shape: (5, 46)`), and `np.argmax(probs, axis=1)` selects the most likely topic index to compare against the true label.

## Expected Outcome

Upon running all cells in the notebook, you can expect:

1. **Data Verification:** Console output confirming the training shape `(8982, 200)` and `46` topic classes, with assertion checks passing.
2. **Training & Evaluation Metrics:** Training accuracy progresses to **~84.72%**, while validation accuracy peaks around **~68.78%**. On the unseen test set, the model achieves **~65.23% accuracy** (reflecting the higher complexity of 46-way topic classification compared to binary sentiment analysis).
3. **Training History Plots:** Side-by-side Matplotlib graphs showing Loss and Accuracy curves across the 10 epochs.
4. **Sample Predictions:** Console output displaying the true vs. predicted topic indices for the first 5 test newswires.