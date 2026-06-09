# Image Classification Project - Cats vs Dogs

A deep learning project that classifies images as cats or dogs using Transfer Learning with MobileNetV2.

## Project Features
- Loads images from folders
- Uses data augmentation
- Uses MobileNetV2 pretrained on ImageNet
- Trains a binary image classifier
- Evaluates accuracy and loss
- Predicts new images
- Saves the trained model

## Dataset Folder Structure
Create a folder named `dataset` like this:

```text
dataset/
  train/
    cat/
    dog/
  validation/
    cat/
    dog/
  test/
    cat/
    dog/
```

Put cat images inside `cat` folders and dog images inside `dog` folders.

## Install
```bash
pip install -r requirements.txt
```

## Train the model
```bash
python src/train.py
```

## Predict one image
```bash
python src/predict.py path/to/image.jpg
```

## Interview Explanation
This project solves a binary image classification problem. It uses Convolutional Neural Networks through MobileNetV2, a pretrained CNN model. Instead of training from scratch, transfer learning helps the model learn faster and perform better with less data.
