# Emotion Recognition

A small desktop app that takes a photo from your webcam, detects your mood with a CNN, and suggests a Spotify playlist that matches it.

## How it works
1. The Tkinter app shows the webcam feed.
2. You press **Take a picture!**
3. The image is resized to 48×48 grayscale and passed to a Keras model.
4. The model predicts **happy**, **sad** or **neutral**, and the app opens a matching playlist.

The model training is in `machineLearning/emotion_pred.ipynb`.

## Tech
Python, TensorFlow/Keras, OpenCV, Tkinter.

## Run it
```bash
pip install -r requirements.txt
python photoDriver.py --output ./pictures
```
