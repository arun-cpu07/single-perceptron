# Single Perceptron

A from-scratch Python implementation of a single perceptron, the building block of a neural network.

- **perceptron.py** this version uses only the python standard libraries.
- **numpy_perceptron.py** this version uses NumPy for faster matrix multiplications


Neither uses scikit-learn or TensorFlow.

Repository: <https://github.com/arun-cpu07/single-perceptron>

## What is a perceptron?

A perceptron works like a very simple neuron: it receives inputs and "fires" (outputs `1`) when a certain threshold is reached, otherwise it outputs `0`.

Two things decide when it fires:

- **Weights:** how much each input matters.
- **Bias:** how easy or hard it is to reach the threshold.

**Training** (also called fitting) is the process of adjusting the weights and bias. You give the perceptron inputs along with the output it *should* produce, and every time it gets one wrong, it nudges the weights and bias to be a little more correct.

## Installation

Clone the repository and set up the environment (the project uses [uv](https://github.com/astral-sh/uv) and needs Python 3.14 or newer):

```bash
git clone https://github.com/arun-cpu07/single-perceptron
cd single-perceptron
uv sync
```

To use the numpy version add the NumPy library which exists as an optional dependency in this project:

```bash
uv sync --extra numpy
```

To use it as a dependency in your own project instead:

Numpy version:
```bash

uv add single-perceptron[numpy] @ git+https://github.com/arun-cpu07/single-perceptron
```

Standard version:
```bash
uv add git+https://github.com/arun-cpu07/single-perceptron

```


## Usage

The `Perceptron` and `NumpyPerceptron` classes provides two methods each:

- `fit(x, y)`: trains the perceptron on the training data.
- `predict(x)`: returns `1` or `0` for a given input, based on what it learned.

Example using an AND gate:

```python
from single_perceptron import Perceptron

X = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 0, 0, 1]

p = Perceptron(max_epoch=100, verbose=True)
p.fit(X, y)

print(p.predict([1, 1]))  # 1
print(p.predict([0, 1]))  # 0
```

However while using NumpyPerceptron class each record is within a square bracket so a single record with multiple feature is given as `p.predict([[0, 1]]) `
```python
from single_perceptron import NumpyPerceptron

x = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 0, 0, 1]

p = NumpyPerceptron(verbose=True)
p.fit(x, y)
print(p.predict([[1, 1]]))  # 1
print(p.predict([[0, 1]]))  # 0

"""The biggest advantage of NumpyPercetron is that it allows multiple records to predicted at once thanks to the matrix operations """

print(p.predict([[0, 0], [1, 0], [0, 1], [1, 1]]))  # 0, 0, 0, 1
```

Apart from them `NumpyPerceptron` provides optional validation dataset and an test dataset feature to measure f1 score, precision, accuracy, recall, specificity:
- `fit(x, y, validation_dataset, validation_labels, test_dataset, test_labels): trains the perceptron on x (training data) and the best weights resolved are used in the validation dataset on each and every epoch completion and stores the best weights resolved based on accuracy in the validation dataset and the test dataset uses the best resolved weights to give the rubrics

```python
q = NumpyPerceptron(max_epoch=1000, verbose=True)
marks_input = [[15], [28], [35], [36], [34], [33], [39], [40], [52], [68], [88], [35.5], [35.9], [36], [36.1]]
marks_labels = [0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1]
marks_input_v = [[14], [25], [32], [35.5], [36.5], [33], [37], [38], [52], [68], [88]]
marks_labels_v = [0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1]
marks_input_t = [[1], [2.7], [30], [35.7], [36.9], [33.9], [37.3], [38.5], [52], [68], [88]]
marks_labels_t = [0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1]
q.fit(marks_input, marks_labels, marks_input_v, marks_labels_v, marks_input_t, marks_labels_t)

'''Output:
The best accuarcy was 1.0 with corresponding weights: [1.98] and bias: -71.10000000000024
Accuracy: 1.0 
 Precision: 1.0 
Recall: 1.0
Specificity: 1.0 
F1 score was: 1.0.
The training converged after 844 runs. The weights are [1.98] and bias is -71.10000000000024
'''
```



To use it in your own program, create a `main.py` in the root folder and add `from single_perceptron import Perceptron` or for NumPy version `from single_perceptron import NumpyPerceptron`

To see the built-in demo (logic gates, pass/fail marks and loan approval), run:

```bash
uv run single-perceptron
```

The perceptron only supports numerical training data so text data should be converted to integers first

The perceptron also acts as a binary classifier meaning it can only classify everything as 0 or 1. So labels must be binary.

## Parameters

| Parameter   | Default | Description                                                                                          |
|-------------|---------|------------------------------------------------------------------------------------------------------|
| `max_epoch` | `100`   | Maximum number of times the perceptron goes through the training data before giving up.              |
| `verbose`   | `False` | When `True`, prints whether training converged or not, along with the final weights and bias.        |

Some `max_epoch` values that work for the examples in this repo:

| Example                       | Epochs needed to converge | `max_epoch` used |
|-------------------------------|---------------------------|------------------|
| Logic gates (AND, OR, NOT, NAND, NOR) | well under 100            | `100` (default)  |
| Pass/fail from marks          | 844                       | `1000`            |
| Loan approval (scaled data)   | 1479                      | `5000`           |

## Limitations

### Linear separability (XOR)

A single perceptron can only solve **linearly separable** problems. This means that if you plot the inputs, the ones that should fire and the ones that shouldn't must be separable by a single straight line.

- AND, OR, NOT, NOR and NAND gates are linearly separable, so the perceptron can learn them.
- XOR is **not** linearly separable. No single straight line can divide the points (0,0), (1,1) from (1,0), (0,1), so a single perceptron will never converge on it. But the NumpyPerceptron enables you to retain the weights and bias from the epoch that had the highest accuracy and **predict** values based on it.

For data that is linearly separable, the perceptron is mathematically guaranteed to find a solution. For data that isn't, it never will. And in such cases when using NumpyPerceptron you can use `predict()` as usual and the results use the best resolved weights during training and is **not** 100% accurate

### Slow convergence and unscaled data (loan example)

Even for linearly separable problems, the perceptron may take an enormous number of steps to converge.

`tests/test_perceptron.py` contains a loan approval dataset. The numbers there are **scaled down by 10000**, because with the raw values the perceptron did not converge (meaning it could not find the line that separates the inputs) even after 1,000,000 iterations.

The result is also not perfectly precise near the boundary: with a loan limit of 30000, values just below it (for example a difference of 29500 or 29950) are still accepted by the perceptron, because it stops at the first line that separates the training data and does not look for the best one. A model that finds the maximum-margin boundary, such as an **SVM**, handles this kind of problem better.

**Tip:** always scale or normalize your inputs before training.

## Project structure

```
src/single_perceptron/
    __init__.py             # exports Perceptron and the demo main()
    perceptron.py           # the step function and the Perceptron class
    numpy_perceptron.py     # the perceptron implemented using NumPy library
tests/
    test_perceptron.py
```

## Running tests

```bash
uv run pytest
```
