# Image Denoising with a Denoising Autoencoder

## Overview & Aim

The goal of this project is to build and train a **Denoising Autoencoder** using TensorFlow and Keras to remove Gaussian noise from grayscale images of handwritten digits (MNIST).

Unlike standard supervised classification, this project uses a **self-supervised learning** approach—no digit labels are required during training. Instead, synthetic noise is added to clean images, and the network is trained to map *noisy inputs* back to their *clean targets*, learning a compressed representation of the underlying digit structures.

> **Note:** While often confused with generative models, this is a **standard deterministic denoising autoencoder**, not a Variational Autoencoder (VAE).

## Prerequisites & Setup Guide

This notebook is designed to run smoothly in **Google Colab** or a local **Jupyter Notebook** environment.

**Dependencies:**

* **TensorFlow / Keras:** For loading the MNIST dataset and building/training the autoencoder.
* **NumPy:** For array reshaping, normalization, Gaussian noise generation, and clipping.
* **Matplotlib:** For plotting side-by-side comparisons of clean, noisy, and denoised digits.

If running locally, install the required packages via `pip`:

```bash
pip install tensorflow numpy matplotlib
```

## Dataset & Preprocessing

This program uses the **MNIST** dataset loaded directly via `tensorflow.keras.datasets.mnist`:

* **Details:** 60,000 training images and 10,000 test images of handwritten digits, each $28 \times 28$ pixels.
* **Flattening & Normalization:** Because this model uses fully connected (`Dense`) layers, each $28 \times 28$ image is flattened into a $784$-dimensional vector (`float32`) and divided by `255` to scale pixel intensities to the $[0, 1]$ range.
* **Gaussian Noise Injection:** Random noise sampled from a standard normal distribution $\mathcal{N}(0, 1)$ is scaled by `noise_factor = 0.2` and added to both training and test images. The corrupted pixel values are then clipped back to $[0.0, 1.0]$ using `np.clip`.

## Network Architecture

The model is a symmetric hourglass `Sequential` autoencoder with **1,146,484** trainable parameters:

* **Input Layer:** Accepts flattened $784$-pixel vectors (`shape: (784,)`).
* **Encoder:**
  * `Dense(500, activation='relu')` — `392,500` parameters
  * `Dense(300, activation='relu')` — `150,300` parameters
* **Bottleneck (Latent Space):**
  * `Dense(100, activation='relu')` — `30,100` parameters. Forces the network to compress each image into a low-dimensional representation of its essential features.
* **Decoder:**
  * `Dense(300, activation='relu')` — `30,300` parameters
  * `Dense(500, activation='relu')` — `150,500` parameters
* **Output Layer:**
  * `Dense(784, activation='sigmoid')` — `392,784` parameters. Outputs reconstructed pixel intensities in the $[0, 1]$ range.

## Training & Visualization Workflow

1. **Compilation:** Compiled using the **Adam** optimizer and **Mean Squared Error (`mean_squared_error`)** loss to measure continuous pixel-wise reconstruction error.
2. **Self-Supervised Training:** Trained for `2` epochs with a `batch_size` of `200`, feeding `x_train_noisy` as the input and `X_train` (clean) as the target, while validating on `(x_test_noisy, X_test)`.
3. **Inference & Plotting:** The trained model denoises `x_test_noisy`, reshapes the $784$-element output vectors back into $28 \times 28$ images, and displays a $3 \times 10$ Matplotlib grid comparing **Clean**, **Noisy**, and **Reconstructed** test digits.

## Expected Outcome

Upon running all cells in the notebook, you can expect:

1. **Data Verification:** Console output confirming the original shapes `(60000, 28, 28)` / `(10000, 28, 28)`, flattened shapes `(60000, 784)` / `(10000, 784)`, and clipped noisy pixel range `0.0 to 1.0`.
2. **Training Metrics:** Rapid drop in reconstruction loss across just 2 epochs—from a training loss of `0.0422` (`val_loss: 0.0200`) in Epoch 1 down to `0.0169` (`val_loss: 0.0139`) in Epoch 2.
3. **Visual Denoising Comparison:** A $3 \times 10$ grayscale figure showing 10 test digits:
   * **Row 1:** Original clean digits.
   * **Row 2:** Corrupted digits with Gaussian noise.
   * **Row 3:** Denoised reconstructions from the autoencoder, clearly removing background noise while retaining recognizable (slightly softened/blurry) digit strokes.