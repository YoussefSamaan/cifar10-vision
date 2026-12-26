# Original implementation · COMP 551

Selected cells from [Miniproject2_Local.ipynb](notebooks/Miniproject2_Local.ipynb). These excerpts preserve the original code and depend on the notebook’s imports and state. Cell indices start at zero. For a standalone implementation, see [scratch.py](../scratch.py).

## Activations and derivatives · cell 23

```python
def ReLU(Z):
    return np.maximum(Z, 0)

def softmax(Z):
    A = np.exp(Z) / sum(np.exp(Z))
    return A

def ReLU_derivative(Z):
    return Z > 0

def one_hot_encoding(value):
   array = np.zeros(np.shape(label_names))
   array[value] = 1;
   return array

def tanh(df):
  return np.tanh(df)

def leaky_relu(df, alpha=0.01):
  leaky_relu_df = np.maximum(df, 0) + alpha*np.minimum(0, df)
  return leaky_relu_df


def leaky_relu_derivative(x, alpha=0.01): #Derivative of a ReLU is 0 for x < 0 and 1 for x > 0. For leaky ReLU, the derivative is the alpha for x < 0.
  return np.where(x > 0, 1, alpha);

def sigmoid(x):
    return 1/(1+np.exp(-1*x))

def sigmoid_derivative(x):
    return sigmoid(x)*(1-sigmoid(x))

def tanh_derivative(x):
    return 1 - np.tanh(x)**2

def pred_class(x, axis=0):
  return np.argmax(x, axis=axis)
```

## Layers, backpropagation and gradient descent · cell 25

```python
from tqdm import tqdm
class LinearLayer():
    def __init__(self,x_size, y_size, reg=None, reg_strength=0.01, norm=False):
        if(norm):
            self.w = np.random.normal(0 , 0.0001, size = (y_size, x_size)) #Not normalizedThe
            self.b = np.random.normal(0 , 0.0001, size = (y_size,1))
        else:
            self.w = np.random.normal(0 , 0.0825, size = (y_size, x_size)) #Normalized
            self.b = np.random.normal(0 , 0.0825, size = (y_size,1))
        self.dw = None
        self.db = None
        self.reg = reg
        self.reg_strength = reg_strength
        self.input = None

    def forward(self, x):
        self.input = x
        return (self.w @ x.T + self.b).T

    def backward(self, gradient):
        self.dw = (self.input.T @ gradient).T
        self.db = np.sum(gradient)

        # Regularization
        if self.reg == "L1":
            self.dw += self.reg_strength * np.abs(self.w)
        elif self.reg == "L2":
            self.dw += self.reg_strength * np.square(self.w)

        return gradient.dot(self.w)


class ReLULayer():
    def __init__(self):
        self.gradient = None

    def forward(self, x):
        self.gradient = np.where(x > 0, 1.0, 0.0)
        return  np.maximum(0, x)

    def backward(self, gradient):
        return gradient * self.gradient


class LeakyReLULayer():
    def __init__(self, alpha=0.01):
        self.alpha = alpha
        self.gradient = None

    def forward(self, x):
        self.gradient = np.where(x > 0, 1.0, self.alpha)
        return  np.where(x > 0, x, x * self.alpha)

    def backward(self, gradient):
        return gradient * self.gradient

class TanHLayer():
    def __init__(self):
        self.gradient = None

    def forward(self, x):
        self.gradient = 1 - np.tanh(x)**2
        return np.tanh(x) # Was "df".

    def backward(self, gradient):
        return gradient * self.gradient


class SoftmaxLayer():
    def __init__(self):
        self.probabilities = None

    def forward(self, x):
        exps = np.exp(x)
        probs = exps / np.sum(exps, axis=-1)[:, None]
        self.probabilities = probs
        return probs

    def backward(self, target):
        return self.probabilities - target #Self.probabilities goes from shape of (250,10) to (50000,10)


def activation_func(f):
        if f == "Relu":
            return ReLULayer()
        elif f == "LeakyReLU":
            return LeakyReLULayer()
        elif f == "Tanh":
            return TanHLayer()

class MLP:
    def __init__(self, functions, layer_units, learning_rate, reg=None, reg_strength=0.01, norm=False):

        self.layers = []
        self.learning_rate = learning_rate
        if len(layer_units) != 0:
            self.layers.append(LinearLayer(1024, layer_units[0],reg, reg_strength, norm))
            self.layers.append(activation_func(functions[0]))
            for i in range(0,len(layer_units)-1):
                self.layers.append(LinearLayer(layer_units[i], layer_units[i+1],reg, reg_strength, norm))
                self.layers.append(activation_func(functions[i+1]))
            self.layers.append(LinearLayer(layer_units[-1], 10 ,reg, reg_strength, norm))
            self.layers.append(SoftmaxLayer())
        else:
            self.layers.append(LinearLayer(1024, 10 ,reg, reg_strength, norm))
            self.layers.append(SoftmaxLayer())
        self.loss_array = []
        self.accuracy_array = []
        self.accuracy_array_test = []

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, target):
        for layer in self.layers[::-1]:
            target = layer.backward(target)


    def fit(self, data_x, data_y, iterations, test_x, test_y):
        labels = np.eye(10)[np.array(data_y)]
        x = np.split(data_x, 200)
        y = np.split(labels, 200)
        n = 0
        opt = GradientDescentOptimizer(self)
        for i in tqdm(range(iterations)):
            predictions = self.forward(x[n])
            loss = -(y[n] * np.log(predictions)).sum(axis=-1).mean()
            self.loss_array.append(loss)
            self.backward(y[n])
            opt.update()
            if(i+1) % 50 == 0:
                #Accuracy for train
                predictions = self.predict(data_x)
                accuracy = np.sum(predictions == data_y) / data_y.size * 100
                #print(accuracy)
                self.accuracy_array.append(accuracy)

                #Accuracy for test
                predictionsT = self.predict(test_x)
                accuracyT = np.sum(predictionsT == test_y) / test_y.size * 100
                #print(accuracyT)
                self.accuracy_array_test.append(accuracyT)
            n=n+1
            if n == 200:
                n = 0

    def predict(self,data_x):
        predictions = self.forward(data_x)
        return np.argmax(predictions, axis = 1)


class GradientDescentOptimizer:
    def __init__(self, mlp):
        self.mlp = mlp

    def update(self):
        for i in range(len(self.mlp.layers)-2,-1,-2):
            self.mlp.layers[i].b -= self.mlp.learning_rate * self.mlp.layers[i].db
            self.mlp.layers[i].w -= self.mlp.learning_rate * self.mlp.layers[i].dw
```
