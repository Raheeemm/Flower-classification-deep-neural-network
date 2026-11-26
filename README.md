# Flower Classification Using a Deep Neural Network

## Overview
This project trains a fully connected Deep Neural Network (DNN) to classify flower images into five categories using TensorFlow/Keras.

**Classes:** daisy, dandelion, roses, sunflowers, tulips  
**Dataset:** TensorFlow Flower Photos  
**Dataset archive:** https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz

## Architecture
Input image (224 × 224 × 3) → Rescaling → Flatten → Dense(128, ReLU) → Dense(5, Softmax)

This implementation has **one hidden layer** with 128 neurons. It is a fully connected DNN, not a CNN.

## Training configuration
| Setting | Value |
|---|---:|
| Image size | 224 × 224 |
| Batch size | 32 |
| Training / validation split | 80% / 20% |
| Epochs | 15 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Sparse categorical crossentropy |
| Metric | Accuracy |

## Recorded training results
From the 15-epoch run recorded during development:

| Metric | Result |
|---|---:|
| Final training accuracy | 50.44% |
| Final validation accuracy | 38.01% |
| Final training loss | 1.2732 |
| Final validation loss | 1.5306 |
| Best validation accuracy | 42.92% (epoch 5) |

The validation accuracy fluctuated substantially. The results indicate that this simple fully connected architecture has limited performance on this image-classification task. More parameters and hidden layers do not automatically guarantee better accuracy.

## Comparison with the shallow linear model
The earlier shallow model used Flatten → Dense(5, Softmax), with no nonlinear hidden layer. This DNN adds Dense(128, ReLU) before the output layer. Both models use the same five-class task.

For a fair comparison, keep the dataset split, image size, preprocessing, and evaluation method consistent.

## Run
1. Open `notebooks/flower_classification_dnn.ipynb` in Google Colab or Jupyter.
2. Run the cells from top to bottom.
3. The notebook downloads and extracts the dataset automatically.
4. Train the model, inspect the curves, evaluate it, and save the model.

## Notes
- The notebook saves the trained model as `flower_classification_dnn.keras`.
- The trained model binary is **not included** in this starter package because it was created in your Colab runtime and was not available as an uploaded file here. Download it from Colab and place it in the repository root if you want to version it.
- The dataset is downloaded at runtime and is not included in this repository.
- The saved model can be loaded with `tf.keras.models.load_model("flower_classification_dnn.keras")`.

## Limitations and future work
- Flattening does not preserve explicit spatial relationships for subsequent layers.
- A dense network does not exploit local image patterns as effectively as convolutional architectures.
- The model has about 19.27 million trainable parameters, which is large relative to this dataset.
- Future experiments could test regularization, dropout, smaller image dimensions, learning-rate changes, and a CNN baseline.
