import numpy as np
try:
    import cupy as cp
except ImportError:
    cp = None

class DenseLayer:
    def __init__(self, n_inputs, n_neurons, activation="relu", xp=np):
        self.xp = xp
        self.W = self.xp.random.randn(n_inputs, n_neurons) * self.xp.sqrt(2 / n_inputs) # To keep the weights small so they don't explode or saturate early on
        self.b = self.xp.zeros((1, n_neurons))
        self.activation = activation
        self.mW = self.xp.zeros_like(self.W)
        self.vW = self.xp.zeros_like(self.W)
        self.mb = self.xp.zeros_like(self.b)
        self.vb = self.xp.zeros_like(self.b)

    def forward(self, X):
        self.X = X
        self.Z = X @ self.W + self.b
        return self.Z

    def backward(self, dZ):
        self.dW = self.X.T @ dZ
        self.db = self.xp.sum(dZ, axis=0, keepdims=True)
        self.dX = dZ @ self.W.T

        return self.dX

    def activation_backward(self, dA):
        if self.activation == "relu":
            return dA * (self.Z > 0)
        elif self.activation == "sigmoid":
            s = self.__sigmoid(self.Z)
            return dA * s * (1 - s)

    def __relu(self, Z):
        return self.xp.maximum(0, Z)
    
    def __sigmoid(self, Z):
        return 1 / (1 + self.xp.exp(-Z))
    
    def __softmax(self, Z):
        exp_Z = self.xp.exp(Z - self.xp.max(Z, axis=1, keepdims=True))
        return exp_Z / self.xp.sum(exp_Z, axis=1, keepdims=True)

    def apply_activation(self, X):
        if self.activation == "relu":
            return self.__relu(X)
        elif self.activation == "sigmoid":
            return self.__sigmoid(X)
        elif self.activation == "softmax":
            return self.__softmax(X)

class NeuralNetwork:

    def __init__(self, layer_sizes, activations=None, loss="bce", use_gpu=False): # l = [64, 32, 1, ...] etc
        if use_gpu:
            if cp is None:
                raise ImportError("CuPy is not installed.")

            print("Using GPU..\n")
            self.xp = cp
        else:
            print("Using CPU..\n")
            self.xp = np

        LOSSES = {
                "bce": self.binary_cross_entropy,
                "cce": self.categorical_cross_entropy,
                "mse": self.mean_squared_error
            }
        if activations is None:
            activations = ["relu"]*(len(layer_sizes) - 2) + ["sigmoid"]
        self.layers = [DenseLayer(a, b, act, self.xp) for a, b, act in zip(layer_sizes[:-1], layer_sizes[1:], activations)]
        self.loss_type = loss
        self.loss_fn = LOSSES[loss]

        self.t = 0

    def binary_cross_entropy(self, y_true, y_pred):
        y_pred = self.xp.clip(y_pred, 1e-15, 1 - 1e-15)

        first_term = y_true * self.xp.log(y_pred)
        second_term = (1 - y_true) * self.xp.log(1 - y_pred)
        loss = -self.xp.mean(first_term + second_term)
        return loss

    def categorical_cross_entropy(self, y_true, y_pred):
        y_pred = self.xp.clip(y_pred, 1e-15, 1 - 1e-15)
        return -self.xp.mean(self.xp.sum(y_true * self.xp.log(y_pred), axis=1))

    def mean_squared_error(self, y_true, y_pred):
        return self.xp.mean((y_pred - y_true)**2)

    def accuracy(self, y_true, y_pred):
        y_true = self.xp.asarray(y_true)
        if self.loss_type == "cce":
            y_true_labels = self.xp.argmax(y_true, axis=1) if y_true.ndim > 1 else y_true
            return self.xp.mean(self.xp.argmax(y_pred, axis=1) == y_true_labels) * 100
        elif self.loss_type == "bce":
            return self.xp.mean((y_pred >= 0.5) == y_true) * 100
        return None

    def forward(self, X):
        X = self.xp.asarray(X)
        A = X
        for layer in self.layers:
            Z = layer.forward(A)
            A = layer.apply_activation(Z)
        
        return A

    def backward(self, y_true, y_pred):
        if self.loss_type in ("bce", "cce"):
            dZ = (y_pred - y_true) / len(y_true)
        elif self.loss_type == "mse":
            dA = 2 * (y_pred - y_true) / len(y_true)
            dZ = self.layers[-1].activation_backward(dA)

        dA = self.layers[-1].backward(dZ)

        for layer in reversed(self.layers[:-1]):
            dZ = layer.activation_backward(dA)
            dA = layer.backward(dZ)

    def _adam_step(self, param, grad, m, v, lr, beta1, beta2, eps):
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad ** 2)
        m_hat = m / (1 - beta1 ** self.t)
        v_hat = v / (1 - beta2 ** self.t)
        param -= lr * m_hat / (self.xp.sqrt(v_hat) + eps)
        return m, v

    def update(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for layer in self.layers:
            layer.mW, layer.vW = self._adam_step(layer.W, layer.dW, layer.mW, layer.vW, lr, beta1, beta2, eps)
            layer.mb, layer.vb = self._adam_step(layer.b, layer.db, layer.mb, layer.vb, lr, beta1, beta2, eps)

    def train(self, X, y, epochs=100, lr=0.001, batch_size=None, verbose=True, verbose_freq=1.0):
        X = self.xp.asarray(X)
        y = self.xp.asarray(y)

        if batch_size is None:
            batch_size = len(X)

        for epoch in range(1, epochs + 1):
            indices = self.xp.random.permutation(len(X))
            X_shuffled, y_shuffled = X[indices], y[indices]
            for i in range(0, len(X), batch_size):
                X_batch = X_shuffled[i : i + batch_size]
                y_batch = y_shuffled[i : i + batch_size]

                y_pred = self.forward(X_batch)
                self.backward(y_batch, y_pred)
                self.update(lr)

            if verbose and verbose_freq > 0:
                every_n = max(1, round(1 / verbose_freq))
                if epoch % every_n == 0:
                    y_all_pred = self.forward(X)
                    self.loss = self.loss_fn(y, y_all_pred)
                    acc = self.accuracy(y, y_all_pred)
                    acc_str = f" | Acc: {acc:.2f}%" if acc is not None else ""
                    print(f"Epoch: {epoch} | Loss: {self.loss}{acc_str}")

    def save(self, path):
        params = {}
        for i, layer in enumerate(self.layers):
            W = layer.W.get() if hasattr(layer.W, "get") else layer.W
            b = layer.b.get() if hasattr(layer.b, "get") else layer.b
            params[f"W{i}"] = W
            params[f"b{i}"] = b
        np.savez(path, **params)

    def load(self, path):
        data = np.load(path)
        for i, layer in enumerate(self.layers):
            layer.W = self.xp.asarray(data[f"W{i}"])
            layer.b = self.xp.asarray(data[f"b{i}"])