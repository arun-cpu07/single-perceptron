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
        self.initWeightsTo0 = True
        self.bestAccuracy = 0
        self.bestWeights = np.array([])
        self.bestBias = 0.0

    def fit(
        self,
        x_inputs,
        y_labels,
        validation_dataset=None,
        validation_labels=None,
        test_dataset=None,
        test_labels=None,
    ):
        update, iteration = True, 1
        x = np.asarray(x_inputs, dtype="float")
        y = np.asarray(y_labels)
        if len(x) == 0 or len(y) == 0:
            raise ValueError("Cannot train with empty values")
        if x.ndim == 1:
            if self.initWeightsTo0:
                self.weights = np.array([0.0])
                print("weights initialised to 0")
            x = np.reshape(x, shape=(x.shape[0], 1))
        else:
            if self.initWeightsTo0:
                self.weights = np.array([0.0] * x.shape[1])
        if self.initWeightsTo0:
            self.bias = 0.0
            print("bias initialised to 0")

        if x.shape[0] != len(y):
            raise ValueError("x and y must have same number of elements")
        self.initWeightsTo0 = False
        self.training_result = "not trained"
        while update and iteration <= self.max_epoch:
            update = False
            for i in range(x.shape[0]):
                ws = x[i] @ self.weights + self.bias
                prediction = (ws > 0).astype(int)
                if y[i] != prediction:
                    cr = self.lr * (y[i] - prediction)
                    self.weights += x[i] * cr
                    self.bias += cr
                    update = True
                    if self.verbose:
                        print(
                            f"Inputs : {x[i]} labels: {y[i]} prediction: {prediction}"
                        )
                        print(f"weights {self.weights}, bias : {self.bias}")
            iteration += 1
            if validation_dataset is None:
                if self.verbose:
                    print("No validation dataset provided. skipping validation.")
            else:
                self.validation(validation_dataset, validation_labels)
                if self.verbose:
                    print(
                        f"\nThe best accuarcy was {self.bestAccuracy} with corresponding weights: {self.bestWeights} and bias: {self.bestBias}"
                    )
        if test_dataset is None:
            if self.verbose:
                print("No testing dataset provided. skipping tests")
        else:
            self.test(test_dataset, test_labels)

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
            if len(self.bestWeights) == 0:  
                ws = x @ self.weights + self.bias
            else :
                ws = x @ self.bestWeights + self.bestBias
            predictions = (ws > 0).astype(int)
            return predictions
        else:
            return "run the training first so the perceptron can learn the weights "

    def validation(self, validation_dataset, validation_labels):
        v = np.asarray(validation_dataset)
        v_y = np.asarray(validation_labels)
        validation = v @ self.weights + self.bias
        predictions = (validation > 0).astype(int)
        accuracy = np.mean(predictions == v_y)
        if accuracy >= self.bestAccuracy:
            self.bestAccuracy = accuracy
            self.bestWeights = self.weights.copy()
            self.bestBias = self.bias

    def test(self, test_dataset, test_labels):
        t = np.asarray(test_dataset)
        t_y = np.asarray(test_labels)
        tp, tn, fp, fn = 0, 0, 0, 0
        test = t @ self.bestWeights + self.bestBias
        test_prediction = (test > 0).astype(int)
        for i in range(len(test_prediction)):
            if test_prediction[i] == t_y[i]:
                if t_y[i] == 1:
                    tp += 1
                else:
                    tn += 1
            else:
                if t_y[i] == 1:
                    fn += 1
                else:
                    fp += 1
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0
        a = (tp + tn) / len(test_prediction) if len(test_prediction) else 0
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall = tp / (tp + fn) if (tp + fn) else 0
        spec = tn / (tn + fp) if (tn + fp) else 0
        print(
            f"Accuracy: {a} \n Precision: {precision} \nRecall: {recall}\nSpecificity: {spec} \nF1 score was: {f1}."
        )
