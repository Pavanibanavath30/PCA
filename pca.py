import os
import cv2
import numpy as np

# -------- Load Dataset --------
def load_images(dataset_path, img_size=(100, 100)):
    images = []
    labels = []
    label = 0

    for person in os.listdir(dataset_path):
        person_path = os.path.join(dataset_path, person)

        if not os.path.isdir(person_path):
            continue

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            # Skip folders / invalid images
            if img is None:
                continue

            img = cv2.resize(img, img_size)
            images.append(img.flatten())
            labels.append(label)

        label += 1

    print("Total images loaded:", len(images))
    return np.array(images).T, np.array(labels)


# -------- PCA Implementation --------
def compute_pca(Face_Db, k):
    mean_face = np.mean(Face_Db, axis=1).reshape(-1, 1)
    A = Face_Db - mean_face

    C = np.dot(A.T, A)
    eigvals, eigvecs = np.linalg.eigh(C)

    idx = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, idx]

    Psi = eigvecs[:, :k]
    Phi = np.dot(Psi.T, A.T)
    omega = np.dot(Phi, A)

    return mean_face, Phi, omega
