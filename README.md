# Emotion Recognition Music Recommender

A desktop app that takes a photo with your webcam, recognizes your facial emotion with a convolutional neural network, and suggests a Spotify playlist that matches your mood.

## Features

- Live webcam preview in a simple Tkinter window
- One-click photo capture
- Emotion prediction with a trained Keras CNN: **happy**, **sad** or **neutral**
- Opens a Spotify playlist that matches the detected emotion
- Saves every captured photo to an output folder

## How It Works

1. The app streams the webcam feed with OpenCV.
2. When you press **Take a picture!**, the frame is saved.
3. The image is converted to 48×48 grayscale, the input size the model was trained on.
4. The model predicts the emotion, and an **Open in Spotify** link opens a matching playlist.

## Tech Stack

- Python 3.8
- TensorFlow 2.3 / Keras
- OpenCV, imutils, Pillow, NumPy
- Tkinter

## Project Structure

```
├── machineLearning/
│   ├── emotion_pred.ipynb   # Model training notebook
│   ├── model.h5             # Trained model
│   └── predictor.py         # Preprocessing and prediction
├── assets/                  # App images
├── photoApp.py              # Tkinter app
├── photoDriver.py           # Entry point
└── requirements.txt
```

## Getting Started

### Requirements
- Python 3.8 (TensorFlow 2.3 does not support newer versions)
- A webcam

### Installation

```bash
git clone https://github.com/RmidaAlaa/Emotion-recognition.git
cd Emotion-recognition
pip install -r requirements.txt
pip install opencv-python matplotlib
```

### Usage

```bash
python photoDriver.py --output ./pictures
```

`--output` is the folder where captured photos are saved.

## Training the Model

Open `machineLearning/emotion_pred.ipynb` in Jupyter to see the data preparation, the CNN architecture and the training steps. The trained weights are saved to `model.h5`.

## Author

**Ala Rmida** – [GitHub](https://github.com/RmidaAlaa)
