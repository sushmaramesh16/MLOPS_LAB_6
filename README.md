# Hyperparameter Tuning Lab - CIFAR-10 Dataset
## IE7374 MLOps | Lab Assignment 6

This lab demonstrates automated hyperparameter tuning using Keras Tuner on the CIFAR-10 image classification dataset. It compares sequential manual tuning against automated RandomSearch to find the optimal model configuration.

## Overview

Developing machine learning models is an iterative process. You start with an initial design then reconfigure until you get a model that can be trained efficiently in terms of time and compute resources. The settings you adjust are called hyperparameters - variables that govern the training process and topology of an ML model that remain constant over the training process and directly impact performance.

This lab demonstrates this process using the CIFAR-10 dataset, a standard benchmark containing 60,000 color images across 10 classes including airplanes, automobiles, birds, cats, deer, dogs, frogs, horses, ships, and trucks. The key demonstration is comparing a manually configured baseline model against a model whose hyperparameters were found automatically using Keras Tuner RandomSearch.

The original lab used Fashion MNIST with the Hyperband tuning strategy. This submission modifies the dataset to CIFAR-10 (harder, RGB, larger), changes the tuning strategy to RandomSearch, expands the search space to include dropout rate tuning and a second tunable Dense layer, and adds comprehensive visualization and model comparison.

## Modifications from Original Lab

Original Lab:
- Dataset: Fashion MNIST (28x28 grayscale, 10 clothing classes)
- Tuner: Hyperband
- Tuned parameters: units in 1 Dense layer, learning_rate
- Architecture: Flatten -> Dense(tuned) -> Dropout(0.2 fixed) -> Dense(10)

This Submission:
- Dataset: CIFAR-10 (32x32 RGB, 10 object classes) - harder classification task
- Tuner: RandomSearch with 5 trials
- Tuned parameters: units_1, units_2, dropout rate, learning_rate
- Architecture: Flatten -> Dense(tuned) -> Dropout(tuned) -> Dense(tuned) -> Dense(10)
- Added: training history plots, side-by-side comparison, model saving

## Features

### Core Functionality

Baseline Model Training: Trains a Dense Neural Network with manually selected hyperparameters as a reference point. Uses Dense(512) -> Dropout(0.2) -> Dense(128) -> Dense(10) architecture with Adam optimizer at lr=0.001 for 5 epochs.

Automated Hyperparameter Search with Keras Tuner: Uses RandomSearch to automatically explore combinations of units_1, units_2, dropout, and learning_rate. Runs 5 trials with EarlyStopping to find the best configuration efficiently.

Best Model Retraining: After the search, rebuilds and retrains the model using the optimal hyperparameters found and evaluates it on the held-out test set.

### Key Enhancements Added

1. Expanded Search Space
- units_1 (Int): 32 to 512 step 32 - first Dense layer neurons
- units_2 (Int): 32 to 256 step 32 - second Dense layer neurons (new vs original)
- dropout (Float): 0.1 to 0.5 step 0.1 - dropout regularization rate (new vs original)
- learning_rate (Choice): 0.01, 0.001, or 0.0001

2. Different Tuning Strategy
The original lab used Hyperband which uses adaptive resource allocation and early stopping via a sports bracket style elimination. This submission uses RandomSearch which randomly samples from the search space for a fixed number of trials. RandomSearch is simpler to interpret and less biased toward early performance, making it a good complement to Hyperband for comparison.

3. Comprehensive Visualizations
- Accuracy curves: Baseline train/val vs Hypertuned train/val per epoch
- Loss curves: Baseline train/val vs Hypertuned train/val per epoch
- All plots saved as high resolution PNG at 150 DPI

4. Model Persistence
- Best model saved as best_model.keras
- Reloadable for future inference without retraining

5. Results Comparison
- Side-by-side loss and accuracy comparison printed to console
- Percentage improvement calculated automatically

## Requirements

tensorflow-macos>=2.16.0
keras-tuner
matplotlib
numpy

## Installation

Step 1 - Set up Python 3.11 using pyenv (required, TensorFlow does not support Python 3.14+):
~/.pyenv/versions/3.11.9/bin/python3 -m venv lab6_env

Step 2 - Activate the environment:
source lab6_env/bin/activate

Step 3 - Install dependencies:
pip install tensorflow-macos keras-tuner matplotlib numpy

Step 4 - Verify TensorFlow installation:
python -c "import tensorflow as tf; print(tf.__version__)"

## Usage

Run the full pipeline with a single command:
python hyper_parameters_tuning.py

Execution steps:
- Step 1: Downloads and preprocesses CIFAR-10 (auto-downloaded on first run ~170MB)
- Step 2: Builds and trains baseline model for 5 epochs
- Step 3: Initializes RandomSearch tuner with 5 trials
- Step 4: Runs hyperparameter search with EarlyStopping
- Step 5: Retrieves best hyperparameters and retrains best model
- Step 6: Evaluates both models on test set and prints comparison
- Step 7: Saves training comparison plot as training_comparison.png
- Step 8: Saves best model as best_model.keras

Expected runtime: approximately 3 to 5 minutes on a modern MacBook.

## Output Structure

MLOPS_LAB6/
- hyper_parameters_tuning.py    main script
- training_comparison.png       accuracy and loss comparison plot
- best_model.keras              saved best hypertuned model
- requirements.txt              dependencies
- README.md
- kt_dir/                       Keras Tuner trial logs (gitignored)
- lab6_env/                     virtual environment (gitignored)

## Performance Metrics

The script tracks and compares the following metrics across both models:

Training accuracy per epoch
Validation accuracy per epoch
Training loss per epoch
Validation loss per epoch
Final test set accuracy
Final test set loss
Percentage improvement from baseline to hypertuned

Expected performance on CIFAR-10 with a plain Dense network:
- Baseline: approximately 40-42% test accuracy
- Hypertuned: approximately 42-45% test accuracy
- Note: CNN architectures would achieve 70-80%+ on CIFAR-10. Dense networks plateau around 42-50% due to lack of spatial feature extraction. The purpose of this lab is to demonstrate the tuning process, not maximize accuracy.

## Visualizations

The script generates a two-panel plot saved as training_comparison.png:

Left panel - Accuracy over epochs showing baseline train, baseline validation, hypertuned train, and hypertuned validation curves together for direct comparison.

Right panel - Loss over epochs showing the same four curves for loss, demonstrating that the hypertuned model converges to a lower loss value.

## Results

Baseline Model:
- Loss: 1.6610
- Accuracy: 41.19%
- Architecture: Dense(512) -> Dropout(0.2) -> Dense(128) -> Dense(10)
- Learning rate: 0.001

Hypertuned Model:
- Loss: 1.5991
- Accuracy: 42.50%
- Improvement: +1.31% accuracy, -0.062 loss

Best Hyperparameters Found by RandomSearch:
- units_1: 256
- units_2: 192
- dropout: 0.1
- learning_rate: 0.001

The hypertuned model uses fewer parameters (837,962) than the baseline (1,640,330) while achieving better accuracy, demonstrating that automated tuning can find more efficient architectures.

## Learning Objectives

- Understand the difference between manual and automated hyperparameter tuning
- Implement Keras Tuner RandomSearch strategy from scratch
- Define a hypermodel with multiple tunable parameters including dropout
- Compare Hyperband vs RandomSearch tuning strategies conceptually
- Use EarlyStopping callbacks during hyperparameter search
- Evaluate and compare baseline vs hypertuned model performance
- Visualize and interpret training history curves

## Resources

Keras Tuner Documentation: https://keras.io/keras_tuner/
TensorFlow Official Tutorial on Keras Tuner: https://www.tensorflow.org/tutorials/keras/keras_tuner
Original Lab Repository: https://github.com/raminmohammadi/MLOps/tree/main/Labs/Model_Development/Hyper_Parameters_Tuning
CIFAR-10 Dataset: https://www.cs.toronto.edu/~kriz/cifar.html
RandomSearch vs Hyperband comparison: https://keras-team.github.io/keras-tuner/documentation/tuners/

## Author
Sushma Ramesh - MS Data Science, Northeastern University
IE7374 MLOps | Lab Assignment 6
