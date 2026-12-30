import numpy as np

class DenseLayer:
    def __init__(self, n_inputs, n_neurons):
        self.W = np.random.randn(n_inputs, n_neurons) * 0.01 # To keep the weights small so they don't explode or saturate early on
        self.b = np.zeros((1, n_neurons))

    def forward(self, X):
        return X @ self.W + self.b

    def __relu(self, Z):
        return np.maximum(0, Z)
    
    def __sigmoid(self, Z):
        return 1 / (1 + np.exp(-Z))

    def apply_activation(self, X, activation="relu"):
        if activation == "relu":
            return self.__relu(X)
        elif activation == "sigmoid":
            return self.__sigmoid(X)

class NeuralNetwork:
    def __init__(self, layer_sizes, activations=None): # l = [64, 32, 1, ...] etc
        self.layers = [DenseLayer(a, b) for a, b in zip(layer_sizes[:-1], layer_sizes[1:])]
        if activations is None:
            activations = ["relu"]*len(self.layers) + ["sigmoid"]
        self.activations = activations

    def forward(self, X):
        A = X
        for layer, act in zip(self.layers, self.activations):
            Z = layer.forward(A)
            A = layer.apply_activation(Z, act)
        
        return A

def binary_cross_entropy(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)

    first_term = y_true * np.log(y_pred)
    second_term = (1 - y_true) * np.log(1 - y_pred)
    loss = -np.mean(first_term + second_term)
    return loss

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

nn = NeuralNetwork([2, 4, 1])
y_pred = nn.forward(X)
print("Predictions:\n", y_pred)
print("Initial loss:", binary_cross_entropy(y, y_pred))