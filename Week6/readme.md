# Music Sequence Generation with Bidirectional LSTM

## Overview & Aim

The goal of this project is to build, train, and evaluate a sequence-to-sequence deep learning model using stacked **Bidirectional Long Short-Term Memory (Bi-LSTM)** layers in TensorFlow/Keras to predict and generate musical note sequences.

Running in a Google Colab environment, this notebook demonstrates the complete workflow of synthetic sequence data preparation, training a recurrent neural network, visualizing training metrics, autoregressively generating new note sequences, plotting a piano-roll representation, and synthesizing playable audio directly in the browser.

## Prerequisites & Setup Guide

This notebook is designed to run in **Google Colab** (with GPU acceleration enabled, such as a T4 GPU), though it can also be run locally in Jupyter Notebook.

**Dependencies:**
* **TensorFlow / Keras:** For building and training the Bidirectional LSTM model.
* **NumPy:** For generating synthetic note sequences and synthesizing audio waveforms.
* **Matplotlib:** For plotting training history and the generated piano-roll.
* **IPython:** For rendering the interactive audio player (`IPython.display.Audio`).

If running locally, install the required packages via `pip`:
```bash
pip install tensorflow numpy matplotlib ipython
```

## Dataset & Data Preparation

Instead of relying on external MIDI files, this project uses a synthetic toy dataset to demonstrate sequence modeling mechanics:

* **Vocabulary Size (`num_notes`):** 50 distinct note indices (`0` to `49`).
* **Sequence Length:** 30 notes per sequence across 1,000 generated sequences (seeded with `np.random.seed(42)` for reproducibility).
* **Next-Step Shifting:**
  * **Inputs (`x_train`):** Notes `0..28` of each sequence.
  * **Targets (`y_train`):** Notes `1..29` (shifted forward by one time step).
* **One-Hot Encoding:** Both inputs and targets are converted to one-hot vectors using `to_categorical`, resulting in a shape of `(1000, 29, 50)`.

## Network Architecture

The model is built using the Keras `Sequential` API:

* **Input Layer:** Accepts sequences of shape `(29, 50)`.
* **Bidirectional LSTM Layer 1:** 128 units (`return_sequences=True`), outputting shape `(29, 256)`.
* **Bidirectional LSTM Layer 2:** 128 units (`return_sequences=True`), outputting shape `(29, 256)`.
* **TimeDistributed Dense (Output) Layer:** Applies a 50-unit `Dense` layer with **Softmax** activation independently to every time step, outputting probability distributions of shape `(29, 50)`.

## Training & Generation Workflow

1. **Compilation & Training:** The model is compiled with the **Adam** optimizer (`learning_rate=0.001`) and **Categorical Crossentropy** loss. It trains for 20 epochs with a batch size of 64 and a 20% validation split.
2. **Autoregressive Generation:** Starting from a seed window (`x_train[0:1]`), the `generate_music` function predicts the next note using greedy decoding (`np.argmax` on the final time step), appends it to the sequence, and slides the input window forward for 50 steps.
3. **Piano-Roll Visualization:** The generated 50-note sequence is mapped onto a 2D binary matrix (`50 x 50`) and plotted with Matplotlib to visualize active notes over time.
4. **Audio Synthesis:** Each generated note index is converted to a MIDI pitch (starting at `48` / C3) and corresponding frequency in Hz. A tone is synthesized using a fundamental sine wave, a second harmonic, and an exponential fade-out envelope (`np.exp(-6 * t)`) to mimic a struck key, then rendered as a playable audio widget at `22050 Hz`.

## Expected Outcome

Upon running all cells in the notebook, you can expect:

1. **Training Metrics:** Loss steadily decreases from `~3.88` to `~0.16`, with training and validation accuracy reaching **~96%** by epoch 20.
2. **Training History Plots:** Side-by-side Matplotlib graphs showing Training vs. Validation Loss and Accuracy over the 20 epochs.
3. **Generated Sequence & Piano-Roll:** A printed list of 50 generated note indices along with a color-coded piano-roll heatmap showing the active notes across time steps. *(Note: Because greedy decoding is used on a model trained on uniform random sequences, the output may collapse into repeating a single note).*
4. **Playable Audio:** An embedded HTML5 audio player in the notebook output allowing you to listen to the synthesized notes directly.