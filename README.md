# ASL Letter Recognition: Real-time American Sign Language Detection

A real-time American Sign Language (ASL) letter recognition system built using computer 
vision and deep learning. MediaPipe extracts hand landmarks from webcam input, which are 
fed into a custom PyTorch multilayer perceptron (MLP) for letter classification.

Submitted for AAI3001: Computer Vision and Deep Learning.

The system achieves **90.38% validation accuracy** on 10 high-frequency ASL letters 
(A, E, I, L, O, R, S, T, U, Y), selected to optimize the balance between model complexity 
and practical keyboard utility.

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge&logo=google&logoColor=white)

---

## Model Architecture

| Component | Detail |
|---|---|
| Feature extraction | MediaPipe Hand Landmarker (21 landmarks, 63-dimensional input) |
| Model type | Custom multilayer perceptron (MLP) |
| Hidden layers | 256 → 128 → 64 neurons |
| Activation | ReLU |
| Regularization | Dropout (30%) after each hidden layer |
| Loss function | CrossEntropyLoss |
| Optimizer | Adam (lr=0.001, weight decay=0.01) |
| LR scheduler | ReduceLROnPlateau (patience=5, factor=0.5) |
| Output classes | 10 (A, E, I, L, O, R, S, T, U, Y) |

---

## Dataset

| # | Dataset | Format | Source |
|---|---|---|---|
| 1 | ASL Alphabet (87,000+ images, 29 classes) | JPG | [Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) |
| 2 | Custom webcam samples (250 images, 5 classes) | CSV landmarks | Collected manually |

The Kaggle dataset uses standardized lighting and professional photography, which causes 
domain adaptation issues with consumer webcams. To address this, 250 custom samples were 
collected across letters A, E, I, L, O under varied lighting conditions, angles, and 
contrast levels to improve real-world generalization.

Data splits: 70% training / 15% validation / 15% test, stratified by class.

---

## Pipeline

1. Raw images are loaded and passed through MediaPipe Hand Landmarker
2. 21 anatomical landmarks (fingertips, joints, palm points) are extracted per image
3. Each landmark yields normalized x, y, z coordinates, producing a 63-dimensional feature vector
4. Kaggle and custom landmarks are merged and label-encoded
5. The MLP is trained with early stopping (patience=8) and learning rate scheduling
6. The trained model is deployed via Flask for real-time webcam inference

---

## Getting Started

**Prerequisites:** Python 3.x, Jupyter Notebook, Git, webcam

```bash
# Clone the repository
git clone https://github.com/mlemxy/asl-recognition
cd asl-recognition

# Create and activate virtual environment (Windows)
py -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Train the model
jupyter notebook main.ipynb

# Run real-time webcam demo
python demo.py

# Run web interface
python app.py
```

---

## Dataset Setup

The training dataset (87,000+ images) is not included in the repository due to size. 
Download it from [Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) and 
structure it as follows:

```
asl-recognition/
├── data/
│   ├── asl_alphabet_train/
│   └── asl_alphabet_test/
├── main.ipynb
└── ...
```

---

## Future Work

- Expand recognition to the full 26-letter ASL alphabet
- Add support for numbers, special characters, and dynamic signs (words and phrases)
- Multi-language sign language support for broader accessibility

---

## References

1. [ASL Alphabet Dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
2. [Google MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
3. [Sign Language Alphabet Recognizer](https://github.com/parakh-gupta/Sign_language_alphabet_recognizer)
4. [Unvoiced Sign Language Translation](https://github.com/grassknoted/Unvoiced)
