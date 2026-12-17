# Tensortorch
A small deep learning framework built from scratch in Python/NumPy.

## Features
- Feedforward layer with customizable parameters
- Wide variety of activation functions
- Loss functions with derivatives
- Training loop 
- Backpropagation algorithm
- Regularization
- Metrics and data plotting

## Example
model = FeedForwardNeuralNet([
    DenseLayer(50, "relu", 784),
    DenseLayer(50, "relu", 50),
    DenseLayer(10, "softmax", 50),
])
model.compile("sgd", "cce", ["accuracy"])
model.fit(x, 0.03, 10, 8, None)

