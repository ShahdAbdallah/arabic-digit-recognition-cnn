import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# -------------------------------
# Preprocessing
# -------------------------------
def preprocess_digit(img, out_size=28, padding=4):
    img = cv2.GaussianBlur(img, (3,3), 0)

    _, th = cv2.threshold(
        img, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    ys, xs = np.where(th > 0)

    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((out_size, out_size), dtype=np.float32)

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()

    crop = th[y1:y2+1, x1:x2+1]

    h, w = crop.shape
    scale = (out_size - 2*padding) / max(h, w)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    crop = cv2.resize(crop, (new_w, new_h))

    canvas = np.zeros((out_size, out_size), dtype=np.uint8)

    y_off = (out_size - new_h) // 2
    x_off = (out_size - new_w) // 2

    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = crop

    return (canvas / 255.0).astype(np.float32)

# -------------------------------
# Load dataset
# -------------------------------
dataset_path = "your_dataset_path_here"

images, labels = [], []

for label in sorted(os.listdir(dataset_path), key=int):
    folder = os.path.join(dataset_path, label)

    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        img = preprocess_digit(img)

        images.append(img)
        labels.append(int(label))

images = np.array(images)
labels = np.array(labels)

# -------------------------------
# Train/Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    images, labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

X_train = X_train.reshape(-1,28,28,1)
X_test  = X_test.reshape(-1,28,28,1)

# -------------------------------
# Model
# -------------------------------
def build_model():
    model = Sequential([
        Input(shape=(28,28,1)),

        Conv2D(32, (3,3), activation='relu'),
        MaxPooling2D((2,2)),

        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D((2,2)),

        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.3),

        Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# -------------------------------
# Train multiple models (Ensemble)
# -------------------------------
models = []

for seed in [1, 7, 21]:
    tf.keras.utils.set_random_seed(seed)

    model = build_model()

    model.fit(
        X_train,
        y_train,
        epochs=20,
        batch_size=32,
        validation_split=0.1,
        verbose=1
    )

    models.append(model)

# -------------------------------
# TTA Functions
# -------------------------------
def shift_image(img, dx=0, dy=0):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (28,28))

def rotate_image(img, angle=0):
    M = cv2.getRotationMatrix2D((14,14), angle, 1.0)
    return cv2.warpAffine(img, M, (28,28))

def make_tta_versions(X):
    X_base = X.copy()

    X_left  = np.array([shift_image(img.reshape(28,28), dx=-1) for img in X_base]).reshape(-1,28,28,1)
    X_right = np.array([shift_image(img.reshape(28,28), dx=1)  for img in X_base]).reshape(-1,28,28,1)
    X_up    = np.array([shift_image(img.reshape(28,28), dy=-1) for img in X_base]).reshape(-1,28,28,1)
    X_down  = np.array([shift_image(img.reshape(28,28), dy=1)  for img in X_base]).reshape(-1,28,28,1)

    X_rot_p = np.array([rotate_image(img.reshape(28,28), 2) for img in X_base]).reshape(-1,28,28,1)
    X_rot_m = np.array([rotate_image(img.reshape(28,28), -2) for img in X_base]).reshape(-1,28,28,1)

    return [X_base, X_left, X_right, X_up, X_down, X_rot_p, X_rot_m]

# -------------------------------
# Prediction (Ensemble + TTA)
# -------------------------------
tta_versions = make_tta_versions(X_test)

all_preds = []

for model in models:
    preds_sum = 0
    for X_ver in tta_versions:
        preds_sum += model.predict(X_ver, verbose=0)

    preds_avg = preds_sum / len(tta_versions)
    all_preds.append(preds_avg)

ensemble_pred = np.mean(all_preds, axis=0)
y_pred = np.argmax(ensemble_pred, axis=1)

# -------------------------------
# Evaluation
# -------------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)

print(classification_report(y_test, y_pred))