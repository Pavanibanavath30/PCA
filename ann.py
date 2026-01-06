import numpy as np

class ANN:
    def __init__(self, input_size, hidden_size, output_size, lr=0.01):
        self.lr = lr
        self.W1 = np.random.randn(input_size, hidden_size)
        self.W2 = np.random.randn(hidden_size, output_size)

    def softmax(self, z):
        exp = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp / np.sum(exp, axis=1, keepdims=True)

    def forward(self, X):
        self.Z1 = np.dot(X, self.W1)
        self.A1 = np.tanh(self.Z1)
        self.Z2 = np.dot(self.A1, self.W2)
        return self.softmax(self.Z2)

    def train(self, X, y, epochs=500):
        y_onehot = np.eye(np.max(y) + 1)[y]

        for _ in range(epochs):
            output = self.forward(X)

            error = output - y_onehot
            dW2 = np.dot(self.A1.T, error)
            dW1 = np.dot(X.T, np.dot(error, self.W2.T) * (1 - self.A1**2))

            self.W2 -= self.lr * dW2
            self.W1 -= self.lr * dW1

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)
