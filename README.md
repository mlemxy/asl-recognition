# ASL Letter Recognition: Real-time American Sign Language Detection

This project develops a real-time American Sign Language (ASL) letter recognition system using computer vision and deep learning techniques. Utilizing MediaPipe for hand landmark detection and PyTorch for neural network implementation, the system achieves accurate classification of ASL letters through webcam input.

My project successfully demonstrates that MediaPipe hand landmarks combined with a simple multilayer perceptron can achieve *90.38*% validation accuracy on ASL letter recognition. Analysis revealed that focusing on the 10 most common English letters (A, E, I, L, O, R, S, T, U, Y) provides an optimal balance between model complexity and practical utility. Further integration of custom webcam data with existing datasets significantly improved model generalization.

## Technologies

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)

The development process began with data collection, combining 87,000+ images from the [Kaggle ASL Alphabet dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) with 250 custom webcam samples. [MediaPipe](ai.google.dev/edge/mediapipe) was employed to extract 21 hand landmarks per image, creating 63-dimensional feature vectors (x, y, z coordinates). A custom PyTorch neural network with three hidden layers (256, 128, 64 neurons) was designed with dropout regularization (30%)and trained using focal loss to handle class imbalance. The final deployment consisting of real-time processing with functioning live prediction is integrated onto Flask for scalability and improvements in the future, which may include:

* Expansion to the **full ASL alphabet** (26 letters).
* Support for **numbers, special characters, and dynamic signs** (words/phrases).
* Multi-language sign language recognition for broader accessibility.

## How to use

To clone and run this application, you will need Git and Python:

```bash
# Clone the repository
git clone https://github.com/mlemxy/asl-recognition
cd asl-recognition

# Create and activate virtual environment (Windows)
py -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Train the model (open Jupyter and run main.ipynb)
jupyter notebook main.ipynb

# Run webcam demo for real-time recognition
python demo.py

# Run web interface
python app.py
```

**Note:** Ensure your webcam is connected for real-time ASL recognition testing. The system recognizes letters A, E, I, L, O, R, S, T, U, and Y. 

---

## Project Structure

The primary training dataset contains over 87,000+ raw image files and is **not included** in this repository due to its large size. If you wish to run the full data processing pipeline, follow these steps to set up the raw images:

### 1. Download from Kaggle

1. Visit the official dataset page: [ASL Alphabet Dataset on Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
2. Click the "Download" button

### 2. Extract and Structure Files

After downloading and unzipping the data, ensure the raw image folders are placed inside a **`data/`** directory in your project root, following the structure below:

```
asl-recognition/
├── data/
│   ├── asl_alphabet_train/   
│   └── asl_alphabet_test/  
├── main.ipynb
└── ...
```

---

## Generative AI Declaration

This project utilized **ChatGPT (OpenAI, GPT-5 model)** as a writing and formatting assistant. ChatGPT was used to:

* Format the README into a professional style.
* Correct grammar and improve readability (main.ipnyb & README.md)
* Reorganize content and code into clear sections with consistent structure.

---

## References

1. **Original Dataset:** [ASL Alphabet Dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) (Foundation for training data)
2. [Sign Language Alphabet Recognizer](https://github.com/parakh-gupta/Sign_language_alphabet_recognizer) (Structure)
3. **Feature Extraction**: [Google MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
4. [Unvoiced Sign Language Translation](https://github.com/grassknoted/Unvoiced) (Further reading)
