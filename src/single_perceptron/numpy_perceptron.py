import numpy as np


def step(ws):
    if ws > 0:
        return 1
    else:
        return 0


class NumpyPerceptron:
    def __init__(self, max_epoch=100, verbose=False):
        self.weights = []
        self.bias = 0.0
        self.lr = 0.1
        self.max_epoch = max_epoch
        self.verbose = verbose
        self.training_result = "not trained"

    def fit(self, x_inputs, y_labels):
        update, iteration = True, 1
        x = np.asarray(x_inputs)
        y = np.asarray(y_labels)
        if len(x) == 0 or len(y) == 0:
            raise ValueError("Cannot train with empty values")
        if x.ndim == 1:
            self.weights = np.array([0.0])
            x = np.reshape(x, shape=(x.shape[0], 1))
        else:
            self.weights = np.array([0.0] * x.shape[1])
        self.bias = 0.0
        if x.shape[0] != len(y):
            raise ValueError("x and y must have same number of elements")
        if x.dtype != "int64":
            raise ValueError("Perceptron only accepts integer data type.")
        while update and iteration <= self.max_epoch:
            update = False
            for i in range(x.shape[0]):
                ws = x[i] @ self.weights + self.bias
                predictions = (ws > 0).astype(int)
                if y[i] != predictions:
                    cr = self.lr * (y[i] - predictions)
                    self.weights += x[i] * cr
                    self.bias += cr
                    update = True
                    if self.verbose:
                        print(f"weights {self.weights}, bias : {self.bias}")
            iteration += 1
        if update:
            if self.verbose:
                print(
                    f"The training didn't converge after {iteration - 1} runs. The weights resolved are {self.weights}"
                )
            self.training_result = "not converged"
        else:
            if self.verbose:
                print(
                    f"The training converged after {iteration - 1} runs. The weights are {self.weights} and bias is {self.bias}"
                )
            self.training_result = "converged"

    def predict(self, x_inputs):
        predictions = np.array([])
        x = np.asarray(x_inputs)
        if x.ndim == 1:
            x = np.reshape(x, shape=(x.shape[0], 1))
        if x.shape[1] != len(self.weights):
            raise ValueError(
                "The number features to predict doesn't match the data used to fit the perceptron"
            )
        if self.training_result == "converged":
            ws = x @ self.weights + self.bias
            predictions = (ws > 0).astype(int)
            return predictions
        elif self.training_result == "not converged":
            return "the training didn't converge. If it a lineraly seperable dataset try increasing max_epoch"
        else:
            return "run the training first so the perceptron can learn the weights "


n = NumpyPerceptron()
x1 = [[0, 0], [0, 1], [1, 0], [1, 1]]
y1 = [0, 0, 0, 1]
n.fit(x1, y1)
print(n.predict(x1))

p = NumpyPerceptron(max_epoch=1000)
x2 = [15, 28, 35, 36, 34, 33, 39, 40, 52, 68, 88]
y2 = [0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1]
p.fit(x2, y2)
print(p.predict([1, 18, 19, 20, 23, 35, 36, 37, 38, 40, 77]))
