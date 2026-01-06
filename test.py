import os
import cv2
import numpy as np
from ann import ANN

# Load trained model
mean_face = np.load("results/mean_face.npy")
Phi = np.load("results/Phi.npy")

num_classes = len(os.listdir("dataset/faces"))

ann = ANN(
    input_size=Phi.shape[0],
    hidden_size=30,
    output_size=num_classes
)

ann.W1 = np.load("results/W1.npy")
ann.W2 = np.load("results/W2.npy")

# Load test image
img_path = "test.jpg"   # place test.jpg in project root
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Test image not found!")
    exit()

img = cv2.resize(img, (100, 100))
img_vec = img.flatten().reshape(-1, 1)

# Mean centering
img_vec = img_vec - mean_face

# Project onto eigenfaces
omega_test = np.dot(Phi, img_vec)

# Predict
prediction = ann.forward(omega_test.T)
confidence = np.max(prediction)
predicted_label = np.argmax(prediction)

if confidence < 0.5:
    print("Imposter detected (not enrolled)")
else:
    print("Recognized person ID:", predicted_label)
    print("Confidence:", confidence)
