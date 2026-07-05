\# Hand Gesture Recognition using CNN



A deep learning-based hand gesture recognition system that classifies hand gestures from images using Convolutional Neural Networks (CNN).



\## Features

\- Automatic train/test split from a single dataset folder

\- CNN-based image classification

\- Saves trained model as `gesture\_model.h5`

\- Prints Accuracy, Precision, Recall, F1-Score, and Confusion Matrix



\## Technologies Used

\- Python

\- TensorFlow/Keras

\- OpenCV

\- NumPy

\- Scikit-learn

\- Matplotlib



\## Dataset Structure

```

dataset/

├── Palm/

├── Fist/

├── ThumbsUp/

├── Victory/

└── Okay/

```



\## Installation

```bash

pip install tensorflow opencv-python numpy scikit-learn matplotlib

```



\## Run the Project

```bash

python hand.py

```



\## Output

\- Trained model: `gesture\_model.h5`

\- Test Accuracy

\- Classification Report

\- Confusion Matrix



\## Note

The dataset and `.h5` file are not included in this repository because of their large size.

