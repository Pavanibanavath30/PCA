import numpy as np
from pca import load_images, compute_pca
from ann import ANN
from sklearn.model_selection import train_test_split

# Load data
Face_Db, labels = load_images("dataset/faces")


# Apply PCA
k = 50
mean_face, Phi, omega = compute_pca(Face_Db, k)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    omega.T, labels, test_size=0.4, random_state=42
)

# Train ANN
ann = ANN(input_size=k, hidden_size=30, output_size=len(set(labels)))
ann.train(X_train, y_train)

# Save model
np.save("results/mean_face.npy", mean_face)
np.save("results/Phi.npy", Phi)
np.save("results/W1.npy", ann.W1)
np.save("results/W2.npy", ann.W2)

print("Training completed")
