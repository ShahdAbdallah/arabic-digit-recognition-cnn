# Arabic Handwritten Digit Recognition using CNN

 Achieved **95.4% accuracy** using CNN ensemble with Test-Time Augmentation (TTA)

---

##  Overview
This project focuses on recognizing handwritten Arabic digits (0–9) using both classical machine learning and deep learning techniques.

The system was progressively improved from traditional methods to a high-performance deep learning model using Convolutional Neural Networks (CNN), ensemble learning, and test-time augmentation.

---

##  Highlights
- Achieved high accuracy (**95.4%**)
- Built a Convolutional Neural Network (CNN) for digit classification
- Used **ensemble learning** (multiple models with different seeds)
- Applied **Test-Time Augmentation (TTA)** to improve robustness
- Compared deep learning results with classical machine learning methods

---

##  Methodology

### 1. Preprocessing
- Gaussian blur for noise reduction
- Thresholding (Otsu)
- Cropping and centering digits
- Normalization to [0,1]

### 2. Classical Methods (Baseline)
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- HOG + SVM

### 3. Deep Learning Model
- CNN with:
  - Conv layers (32, 64 filters)
  - MaxPooling
  - Dense layer (128 neurons)
  - Dropout (0.3)
- Trained using Adam optimizer

### 4. Improvements
- Multiple CNN models with different random seeds
- Ensemble averaging
- Test-Time Augmentation (shift + rotation)

---

## Dataset
- ~9,350 grayscale images
- 10 classes (digits 0–9)
- Image size: 28×28
- Balanced dataset

---

##  Results

### Final Model (Best Performance)
- Accuracy: **95.4%**
- High precision and recall across most classes

### Classical Methods Comparison
- KNN: ~48%
- SVM: ~52%
- HOG + SVM: ~75%

 Deep learning significantly outperformed classical approaches

---

##  Technologies Used
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Scikit-learn
- Matplotlib & Seaborn

---

##  How to Run

### 1. Install dependencies
```bash
pip install tensorflow opencv-python numpy scikit-learn matplotlib seaborn