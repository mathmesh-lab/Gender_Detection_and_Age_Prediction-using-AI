Gender Prediction & Age Estimation using AI
Project Overview

This project is an AI-powered application that predicts gender and estimates age from facial images. Using Convolutional Neural Networks (CNNs), the model analyzes input images and provides an estimated gender (Male/Female) and age. It is designed for educational purposes and demonstrates the practical application of deep learning in image recognition.

Key Features

Gender Prediction: Determines whether a person is male or female.

Age Estimation: Provides an approximate age of the person.

Face Detection: Uses a pre-trained Haar Cascade classifier to detect faces in images.

Training & Prediction: Script can train a model on your dataset and perform predictions on new images.

Modular & Configurable: Adjustable parameters such as image size, batch size, learning rate, and number of epochs.

Project Structure

Task_2/
├── Data_set/ # Folder containing facial images for training
├── Gender Prediction & Age Estimation using AI.py # Main script for training & prediction
├── haarcascade_frontalface_default.xml # Pre-trained Haar cascade for face detection
├── age_gender_env.yml # Environment configuration file
├── hex_env/ # Optional virtual environment folder
└── config.yml # Configuration file for dataset and training parameters

Folder Details:

Data_set/: Contains images for training. Organize images in subfolders by gender if possible.

haarcascade_frontalface_default.xml: Used for detecting faces in images.

config.yml: Stores training parameters like batch size, epochs, and learning rate.

hex_env/ and age_gender_env.yml: Help manage Python dependencies.

Requirements

Python 3.8 or higher

TensorFlow 2.x

OpenCV

NumPy

Matplotlib

PyYAML

scikit-learn

Install dependencies with:
pip install tensorflow opencv-python numpy matplotlib pyyaml scikit-learn

Configuration

All parameters can be configured in config.yml. Example:

dataset:
  path: "Data_set/"
  img_size: 128

training:
  batch_size: 32
  epochs: 50
  learning_rate: 0.001
  validation_split: 0.2

output:
  model_path: "saved_model/"

dataset.path: Path to the folder containing your training images.

img_size: Dimensions for resizing input images.

batch_size: Number of images processed per batch during training.

epochs: Total number of training iterations.

learning_rate: Learning rate for the optimizer.

validation_split: Fraction of dataset reserved for validation.

model_path: Location to save the trained model.

Usage


Install dependencies:
pip install -r requirements.txt

Configure your dataset and training parameters in config.yml.

Run the main script:
python "Gender Prediction & Age Estimation using AI.py"

The model will train and save the trained weights to the model_path specified in the configuration.

Notes

The project uses Haar Cascade for face detection to ensure only faces are analyzed by the CNN.

Both training and prediction functionalities are included in the main script.

If config.yml is missing or incorrectly configured, a FileNotFoundError will occur.

Troubleshooting

FileNotFoundError: 'config.yml' → Ensure the file exists in the root directory and paths are correct.

TensorFlow Warnings → Some warnings may appear during training; they are generally safe to ignor