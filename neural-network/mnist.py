import os, gzip, urllib.request
import numpy as np
from nn import NeuralNetwork
import matplotlib.pyplot as plt

def load_mnist(data_dir="mnist_data"):
    os.makedirs(data_dir, exist_ok=True)
    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files = {
        "train_img": "train-images-idx3-ubyte.gz",
        "train_lbl": "train-labels-idx1-ubyte.gz",
        "test_img":  "t10k-images-idx3-ubyte.gz",
        "test_lbl":  "t10k-labels-idx1-ubyte.gz",
    }
    for name, fname in files.items():
        path = os.path.join(data_dir, fname)
        if not os.path.exists(path):
            print(f"Downloading {fname}...")
            urllib.request.urlretrieve(base_url + fname, path)

    with gzip.open(os.path.join(data_dir, files["train_img"]), "rb") as f:
        X_train = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)
    with gzip.open(os.path.join(data_dir, files["train_lbl"]), "rb") as f:
        y_train = np.frombuffer(f.read(), np.uint8, offset=8)
    with gzip.open(os.path.join(data_dir, files["test_img"]), "rb") as f:
        X_test = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)
    with gzip.open(os.path.join(data_dir, files["test_lbl"]), "rb") as f:
        y_test = np.frombuffer(f.read(), np.uint8, offset=8)

    return X_train, y_train, X_test, y_test

X_train, y_train, X_test, y_test = load_mnist()
X_train = X_train.astype(np.float32) / 255.0
X_test = X_test.astype(np.float32) / 255.0
y_train_oh = np.eye(10)[y_train] # one-hot

nn = NeuralNetwork([784, 128, 64, 10], ["relu", "relu", "softmax"], loss="cce", use_gpu=False)
nn.train(X_train, y_train_oh, epochs=10, lr=0.001, batch_size=64)

weights_path = os.path.join(os.path.dirname(__file__), "mnist_weights.npz")
nn.save(weights_path)
print(f"Saved weights to {weights_path}")

y_pred = nn.forward(X_test)
accuracy = nn.accuracy(y_test, y_pred)
print(f"Test Accuracy: {accuracy:.2f}%")

idx = np.random.randint(len(X_test))
sample = X_test[idx:idx+1]  # keep 2D shape (1, 784)
out = nn.forward(sample)
if hasattr(out, "get"):
    out = out.get()
pred = int(np.argmax(out))

plt.imshow(X_test[idx].reshape(28, 28), cmap="gray")
plt.title(f"Predicted: {pred} | Actual: {y_test[idx]}")
plt.axis("off")
plt.show()