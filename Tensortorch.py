import numpy as np
import time
import random
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras.utils import to_categorical

(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

X_train = X_train.reshape(-1, 28 * 28).astype('float32') / 255.0

y_train = to_categorical(y_train, num_classes=10)

X_train = X_train.reshape(X_train.shape[0], -1)

def _parse_regularizer(reg):
    if reg is None: return None
    if isinstance(reg, tuple):
        if len(reg) == 2:
            name, value = reg
            name = str(name).lower()
            if name == "l1": return L1(value)
            if name == "l2": return L2(value)
            if name == "l1l2":
                if not isinstance(value, (tuple, list, dict)):
                    return L1L2(value, value)
                if isinstance(value, (tuple, list)) and len(value) == 2:
                    return L1L2(value[0], value[1])
                if isinstance(value, dict):
                    return L1L2(value.get("l1", 0.0), value.get("l2", 0.0))
                raise ValueError("L1L2 second element must be scalar, (l1,l2), or {'l1':..,'l2':..}")
            
                
            raise ValueError(f"Unknown Regularizer {name}")
        elif len(reg) == 3 and str(reg[0].lower).lower() == "l1l2":
            _, l1v, l2v = reg
            return L1L2(l1v, l2v)
        else:
            raise ValueError("Regularizer tuple must be ('l1', w) | ('l2', w) | ('l1l2', w) | ('l1l2', (l1, l2)) | ('l1l2', l1, l2)")
    return reg

class DenseLayer():

    def __init__(self, neurons, activation, inputs, kernel_regularizer=None, bias_regularizer=None, activity_regularizer=None, kernel_initializer="he", bias_initializer="zeros"):
        relu_family = {"relu", "leaky_relu", "prelu", "elu", "selu", "swish", "gelu"}

        if kernel_initializer.lower() == "he":
            scale = np.sqrt(2.0 / inputs)
        elif kernel_initializer.lower() == "xa" or "gl":
            scale = np.sqrt(1.0 / inputs)
        else:
            raise ValueError("Initializer not recognized / Not a valid input")
        
        if bias_initializer.lower() == "zeros" or "zero":
            self.biases = np.zeros((neurons, 1))
        elif bias_initializer.lower() == "ones" or "one":
            self.biases = np.ones((neurons, 1))
        else:
            raise ValueError("Initializer not recognized / Not a valid input")
        
        scale = np.sqrt(2.0 / inputs) if activation in relu_family else np.sqrt(1.0 / inputs)

        self.weights = np.random.randn(neurons, inputs) * scale
        self.biases = np.zeros((neurons, 1))
        self.activation = activation
        
        self.kernel_regularizer = _parse_regularizer(kernel_regularizer)
        self.bias_regularizer = _parse_regularizer(bias_regularizer)
        self.activity_regularizer = _parse_regularizer(activity_regularizer)
 
        if activation == "prelu":
            self.alpha = np.full((neurons, 1), 0.25, dtype=float)

    def forward(self, inputs):

        if inputs.ndim ==1:
            inputs = inputs.reshape(-1, 1)
        output = np.dot(self.weights, inputs) + self.biases
        
        act = self.activation
        if act == "prelu":
            z = prelu(output, self.alpha)
        else:
            try:
                z = ACT_FORWARD.get(act, lambda x: x)(output)
            except Exception as e:
                raise ValueError(f"Unknown Activation Function {e}")
        
        return output, z
    
def ReLU(inputs):
    return np.maximum(0, inputs)

def dReLU(inputs):
    return 1.0 * (inputs > 0)
 
def leaky_relu(inputs, alpha=0.01):
    return np.where(inputs > 0, inputs, alpha * inputs)

def dleaky_relu(inputs, alpha=0.01):
    return np.where(inputs > 0, 1.0, alpha).astype(inputs.dtype)
    
def elu(inputs, alpha=1.0):
    return np.where(inputs > 0, inputs, alpha * (np.exp(inputs) - 1))

def delu(inputs, alpha=1.0):
    return np.where(inputs > 0, 1.0, alpha*np.exp(inputs))
    
def selu(inputs):
    alpha, scale = 1.67326, 1.0507
    return scale * np.where(inputs > 0, inputs, alpha * (np.exp(inputs) - 1))

def dselu(inputs):
    alpha, scale = 1.67326, 1.0507 
    return scale * np.where(inputs > 0, 1.0, alpha*np.exp(inputs))
    
def softplus(inputs):
    return np.log1p(np.exp(-np.abs(inputs))) + np.maximum(inputs, 0)

def dsoftplus(inputs):
    
    return sigmoid(inputs)
    
def swish(inputs):
    return inputs / (1 + np.exp(-inputs))

def dswish(inputs):
    s = sigmoid(inputs)
    return s + inputs * s * (1.0 - s)
    
def prelu(inputs, alpha):
    return np.where(inputs > 0, inputs, alpha * inputs)

def dprelu(inputs, alpha):
    return np.where(inputs > 0, 1.0, alpha).astype(inputs.dtype)
    
def gelu(inputs):
    return 0.5 * inputs * (1 + np.tanh(np.sqrt(2/np.pi) * (inputs + 0.044715 * (inputs ** 3))))

def dgelu(inputs):
    t = np.tanh(np.sqrt(2/np.pi) * (inputs + 0.044715 * (inputs**3)))
    dt = (1 - t**2) * np.sqrt(2/np.pi) * (1 + 3*0.044715*(inputs**2))
    return 0.5 * (1 + t) + 0.5 * inputs * dt

def sigmoid(inputs):
    return 1/(1+np.exp(-inputs))

def dsigmoid(inputs):
    s = 1.0 / (1.0 + np.exp(-inputs))
    return s * (1.0 - s)
    
def tanh(inputs):
    return np.tanh(inputs)

def dtanh(inputs):
    return 1 - np.tanh(inputs) ** 2
    
def softmax(inputs):
    x = inputs - np.max(inputs, axis=0, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=0, keepdims=True)
    

ACT_FORWARD = {
    "relu": ReLU, "sigmoid": sigmoid, "tanh": tanh, "leaky_relu": leaky_relu,
    "elu": elu, "selu": selu, "softplus": softplus, "swish": swish,
    "gelu": gelu, "softmax": softmax

}

ACT_DERIVATIVE = {
    "relu": dReLU, "sigmoid": dsigmoid, "tanh": dtanh,
    "elu": delu, "selu": dselu, "softplus": dsoftplus, "swish": dswish,
    "gelu": dgelu,

}
    
class LossFunction():

    def __init__(self, type):
        self.type = type

    def calculate(self, output, y):
        if self.type == "cce":
            losses = self.categorical_crossentropy(output, y)
        
        elif self.type == "bce":
            losses = self.binary_crossentropy(output, y)
        
        elif self.type == "ce":
            losses = self.crossentropy(output, y)
        
        elif self.type == "mse":
            losses = self.mean_squared_error(output, y)

        else:
            raise ValueError("Unknown Loss Function")

        data_loss = np.mean(losses)
        return data_loss
    
    def categorical_crossentropy(self, y_predicted, y_true):
        samples = len(y_predicted)
        y_predicted_clipped = np.clip(y_predicted, 1e-7, 1-1e-7)
        correct_confidences = 0

        if len(y_true.shape) == 1:
            correct_confidences = y_predicted_clipped[range(samples), y_true]
        
        elif len(y_true.shape) == 2:
            

            correct_confidences = np.sum(y_predicted_clipped*y_true, axis=1)

            
            
        epsilon = 1e-8
        
        negative_log_likelihoods = -np.log(correct_confidences + epsilon)
        return negative_log_likelihoods
    
    def crossentropy(self, y_predicted, y_true):
        y_predicted = np.asarray(y_predicted)
        if y_predicted.ndim == 2 and y_predicted.shape[1] > 1:
            return self.categorical_crossentropy(y_predicted, y_true)
        return self.binary_crossentropy(y_predicted, y_true)

    def binary_crossentropy(self, y_predicted, y_true):
        y_predicted = np.asarray(y_predicted)
        y_true = np.asarray(y_true)

        if y_predicted.ndim == 1:
            y_predicted = y_predicted[:, None]
        if y_true.ndim == 1:
            y_true = y_true[:, None]
            
        y_predicted = np.clip(y_predicted, 1e-7, 1 - 1e-7)

        bce = -(y_true * np.log(y_predicted + 1e-8) + (1.0 - y_true) * np.log(1.0 - y_predicted + 1e-8))

        return np.mean(bce, axis=1)
    
    def mean_squared_error(self, y_predicted, y_true):
        num = np.mean((y_true - y_predicted) ** 2)
        return num
    



class Dropout():

    def __init__(self, value):
        self.value = float(value)
        self.training = True
        self.mask = None

    def forward(self, inputs):
        if inputs.ndim == 1:
            inputs = inputs.reshape(-1, 1)
        if self.training and self.value > 0.0:
            keep = 1.0 - self.value
            self.mask = (np.random.rand(*inputs.shape) < keep).astype(inputs.dtype)
            out = (inputs * self.mask) / keep
            return inputs, out
        else:
            self.mask = None
            return inputs, inputs

    def backward(self, delta):
        if self.training and self.value > 0.0:
            keep = 1.0 - self.value
            return (delta * self.mask) / keep
        return delta

            
class L1():

    def __init__(self, value):
        self.value = float(value)

    def loss(self, inputs):
        return self.value * np.sum(np.abs(inputs))
    
    def grad(self, inputs):
        return self.value * np.sign(inputs)
        
    
class L2():

    def __init__(self, value):
        self.value = float(value)
    
    def loss(self, inputs):
        return 0.5 * self.value * np.sum(inputs * inputs)
    
    def grad(self, inputs):
        return self.value * inputs
    
class L1L2():
    def __init__(self, l1=0.0, l2=0.0):
        self.l1 = float(l1); self.l2 = float(l2)
        self._l1 = L1(self.l1) if self.l1 else None
        self._l2 = L2(self.l2) if self.l2 else None
    def loss(self, inputs):
        s = 0.0
        if self._l1:
            s += self._l1.loss(inputs)
        if self._l2:
            s += self._l2.loss(inputs)
        return s
    def grad(self, inputs):
        g = 0.0
        if self._l1:
            g = g + self._l1.grad(inputs)
        if self._l2:
            g = g + self._l2.grad(inputs)
        return g



class Plot():

    def __init__(self, title="Training history"):
        self.title = title
    
    @staticmethod
    def _moving_avg(x, window=5):
        if window <= 1 or len(x) < window:
            return np.array(x, dtype=float)
        c = np.cumsum(np.insert(x, 0, 0.0))
        return (c[window:] - c[:-window]) / float(window)

    def plot_history(self, history, size=(8,5), keys=("loss",), smooth=None):
        plt.figure(figsize=size)
        for k in keys:
            if k not in history:
                continue
            y = history[k]
            if smooth is not None:
                y = self._moving_avg(y, window=smooth)
                x = np.arange(1, len(y)+1)
                plt.plot(x, y, label=f"{k} (smoothed)")
            else:
                x = np.arange(1, len(y)+1)
                plt.plot(x, y, label=k)
            plt.title(self.title)
            plt.xlabel("Epoch")
            plt.ylabel("Value")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

    def compare_histories(self, histories, labels=None, key="loss", smooth=None):
        plt.figure(figsize=(8,5))
        if labels is None:
            labels = [f"Run {i+1}" for i in range(len(histories))]
        for hist, lbl in zip(histories, labels):
            if key not in hist:
                continue
            y = hist[key]
            if smooth is not None:
                y = self._moving_avg(y, window=smooth)
            x = np.arange(1, len(y)+1)
            plt.plot(x, y, label=lbl)
        plt.title(f"Comparison: {key}")
        plt.xlabel("Epoch")
        plt.ylabel(key.capitalize())
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()







class FeedForwardNeuralNet():

    def __init__(self, layers):
        self.layers = layers
        self.size = len(layers)
        self.optimizer = None
        self.loss = None
        self.metrics = None
        self.decoupled_weight_decay = False
        self.history = {"loss": [], "batch_loss": []}
        
    
    def feedforward(self, inputs):
       
       if inputs.ndim == 1:
           inputs = inputs.reshape(-1, 1)
           
       
       z = inputs
       for layer in self.layers:
           output, z = layer.forward(z)
       return output, z
    
    def feedforwardlist(self, inputs):

        if inputs.ndim == 1:
            inputs = inputs.reshape(-1, 1)

        z = inputs
        output_list = []
        zlist = [inputs]
        for layer in self.layers:
            output, z = layer.forward(z)
            output_list.append(output)
            zlist.append(z)
        
        return output_list, zlist
    
    def _regularization_loss_for_batch(self, inputs=None, *, include_params=True, include_activity=True):
        reg = 0.0
        for i, layer in enumerate(self.layers, start=1):
            if include_params and hasattr(layer, "weights"):
                if getattr(layer, "kernerl_regularizer", None) is not None:
                    reg += layer.kernel_regularizer.loss(layer.weights)
                if getattr(layer, "bias_regularizer", None) is not None:
                    reg += layer.bias_regularizer.loss(layer.biases)
 
            if include_activity and inputs is not None and getattr(layer, "activity_regularizer") is not None:
                A = inputs[i]
                reg += layer.activity_regularizer.loss(A)
        return float(reg)

    
    def mse_derivative(self, input, correct):
        n = len(correct)
        return (2 / n) * (input - correct)
    
    def cce_derivative(self, input, correct):
        epsilon = 1e-8
        return -correct / (input + epsilon)
    
    def cce_derivative_with_softmax(self, input, correct):
        if input.ndim == 1:
            input = input.reshape(-1, 1)
        
        if correct.ndim == 1:
            correct = correct.reshape(-1, 1)
        return (input - correct)
    
    def bce_derivative(self, input, correct):
        input = np.clip(input, 1e-7, 1 - 1e-7)
        return -(correct / input) + ((1.0 - correct) / (1.0 - input))
    
    def ce_derivative(self, input, correct):
        inputs = input if input.ndim == 2 and input.shape[1] > 1 else input.reshape(-1, 1)
        if inputs.shape[1] > 1:
            return self.cce_derivative(input, correct)
        return self.bce_derivative(input, correct)
    
    def sigmoid_derivative(self, input):
        s = 1.0 / (1.0 + np.exp(-input))
        return s * (1.0 - s)
    
    def relu_derivative(self, input):
        return 1.0 * (input > 0)
    
    def tanh_derivative(self, input):
        return 1 - np.tanh(input)**2
    
    def compile(self, optimizer, loss, metrics):
        self.optimizer = optimizer
        self.loss = loss
        self.metrics = metrics

        for m in metrics:
            if m not in self.history:
                self.history[m] = []

        for extra in ("reg_loss", "total_loss"):
            if extra not in self.history:
                self.history[extra] = []
    
    def fit(self, training_data, learning_rate, epochs, mini_batch_size, test_data=None):
        if test_data: n_test = len(test_data)
        n = len(training_data)
        optimizer = Optimizer(self.optimizer)
        loss = LossFunction(self.loss)

        metrics = Metrics(self.metrics)

        print("Epochs to run: ", epochs)

        for i in range(epochs):

            print("i =", i)

            random.shuffle(training_data)
            mini_batches = [training_data[k:k+mini_batch_size] for k in range(0, n, mini_batch_size)]
            epoch_loss_sum = 0.0
            epoch_count = 0
            for mini_batch in mini_batches:

                new_weights = [np.zeros_like(layer.weights) if hasattr(layer, "weights") else None for layer in self.layers]
                new_biases = [np.zeros_like(layer.biases) if hasattr(layer, "biases") else None for layer in self.layers]
                for x, y in mini_batch:

                    new_w, new_b = self.backprop(x, y)

                    for layer in range(len(self.layers)):
                        if new_w is not None:
                            new_weights[layer] += new_w[layer]
                        if new_b is not None:
                            new_biases[layer] += new_b[layer]
                    # new_weights = [nw+nwg for nw, nwg in zip(new_weights, new_w)]
                    # new_biases = [nb+nbg for nb, nbg in zip(new_biases, new_b)]
                optimizer.optimize(self, mini_batch, learning_rate, new_weights, new_biases)

                X_batch = np.array([x for x, _ in mini_batch])
                Y_batch = np.array([y for _, y in mini_batch])

                probs = []
                for xb in X_batch:
                    _, aL = self.feedforward(xb)
                    probs.append(aL.ravel())
                
                probs = np.asarray(probs, dtype=np.float32)

                train_loss = loss.calculate(probs, Y_batch)

                
                wb_reg = self._regularization_loss_for_batch(include_params=True, include_activity=False)

                act_reg = 0.0
                for xb in X_batch:
                    _, zlist = self.feedforwardlist(xb)
                    act_reg += self._regularization_loss_for_batch(zlist, include_params=False, include_activity=True)
                act_reg /= max(1, len(X_batch))

                total_batch_loss = train_loss + wb_reg + act_reg

                bsz = len(mini_batch)
                epoch_loss_sum += float(total_batch_loss) * bsz
                epoch_count += bsz
                
            train_inputs = np.array([x for x, _ in training_data])
            train_labels = np.array([y for _, y in training_data])

            probs_all = []
            for x in train_inputs:
                _, aL = self.feedforward(x)
                probs_all.append(aL.ravel())
            probs_all = np.asarray(probs_all, dtype=np.float32)

            epoch_data_loss = loss.calculate(probs_all, train_labels)

            wb_reg_epoch = self._regularization_loss_for_batch(inputs=None, include_params=True, include_activity=False)

            k = min(mini_batch_size, len(train_inputs))

            idx = np.random.choice(len(train_inputs), k,replace=False)

            act_reg_epoch = 0.0

            for i_s in idx:
                _, zlist_sample = self.feedforwardlist(train_inputs[i_s])
                act_reg_epoch += self._regularization_loss_for_batch(zlist_sample, include_params=False, include_activity=True)
            
            act_reg_epoch /= max(1, k)

            epoch_avg_loss = epoch_loss_sum / max(1, epoch_count)
            epoch_report_loss = epoch_data_loss + wb_reg_epoch + act_reg_epoch

            print(f"DEBUG epoch i={i}")

            
            print(f"Epoch {i+1}: Training Loss (average over batches): {epoch_avg_loss:.6f} | Report Loss: {epoch_report_loss:.6f}")

            train_metrics = {'loss': epoch_report_loss}

            for metric_name in metrics.metrics:
                if metric_name != 'loss':
                    metric_value = metrics.calculate(metric_name, probs_all, train_labels)
                    train_metrics[metric_name] = metric_value
            
            metrics.evaluation(**train_metrics)

            self.history["loss"].append(float(epoch_report_loss))
            self.history["batch_loss"].append(float(epoch_avg_loss))
            self.history["reg_loss"].append(float(wb_reg + act_reg))
            self.history["total_loss"].append(float(epoch_report_loss))
            for k, v in train_metrics.items():
                if k == "loss":
                    continue
                self.history[k].append(v if np.isscalar(v) else float(v))

            # train_metrics_str = f"Epoch {i + 1}: Training "
            # for metric_name, metric_value in train_metrics.items():
            #     train_metrics_str += f"{metric_name.capitalize()}: {metric_value}, "
            msg = f"Epoch {i+1}: " + ", ".join(f"{k.capitalize()}: {v}" for k, v in train_metrics.items())
            print(msg)
            if test_data:
                print("Epoch {0}: {1} / {2}".format(i + 1, self.evaluate(test_data), n_test))
            else:
                print("Epoch {0} complete".format(i + 1))

        return self.history

    def evaluate(self, test_data):
        metrics = Metrics(self.metrics)

        for x, y in test_data:
            _, activated_output = self.feedforward(x)
            for metric_name in metrics:
                metric_value = metrics.calculate(metric_name, activated_output, y)
                metrics.evaluation(metric_name, metric_value)
        return metrics.metric_values

    
    def predict(self, input_data):
        predictions = []
        for x in input_data:
            _, output = self.feedforward(x)
            predicted_label = np.argmax(output)
            predictions.append(predicted_label)
        return predictions
    
    def summary(self):
        loss_function = "Loss Function: " + str(self.loss)
        optimizer = "optimizer: " + str(self.optimizer)
                                        
        metrics = "Metrics: " + str(self.metrics)
        layer_info = "\nLayers:\n"
        for i, layer in enumerate(self.layers):
            layer_info += f"Layer {i + 1}: + {layer.activation} \n"
            layer_info += f"Weights: {layer.weights}\n"
            layer_info += f"Biases: {layer.biases}\n"
        return loss_function + "\n" + optimizer + "\n" + metrics + "\n" + layer_info


    def backprop(self, inputs, correct):

        if inputs.ndim == 1:
            inputs = inputs.reshape(-1, 1)

        



        if correct.ndim == 1:
            correct = correct.reshape(-1, 1)

        new_weights = [np.zeros_like(layer.weights) for layer in self.layers]
        new_biases = [np.zeros_like(layer.biases) for layer in self.layers]

        for layer in self.layers:
            if getattr(layer, "activation", None) == "prelu":
                layer._grad_alpha = np.zeros_like(layer.alpha)

        output, z = self.feedforwardlist(inputs)


        if self.loss == "cce" and self.layers[-1].activation == "softmax":
            delta = self.cce_derivative_with_softmax(z[-1], correct)
        else:

            if self.loss == "mse":
                grad_loss = self.mse_derivative(z[-1], correct)
            elif self.loss == "bce":
                grad_loss = self.bce_derivative(z[-1], correct)
            elif self.loss == "ce":
                grad_loss = self.ce_derivative(z[-1], correct)
            else:
                grad_loss = self.cce_derivative(z[-1], correct)
            if self.layers[-1].activation == "prelu":
                act_prime = dprelu(output[-1], self.layers[-1].alpha)
            elif self.layers[-1].activation in ACT_DERIVATIVE:
                act_prime = ACT_DERIVATIVE[self.layers[-1].activation](output[-1])
            else:
                act_prime = np.ones_like(output[-1])

            delta = grad_loss * act_prime


        

        

        a_prev = z[-2]
        new_weights[-1] = delta @ a_prev.T
        new_biases[-1] = delta

        if getattr(self.layers[-1], "activation", None) == "prelu":
            zL = output[-1]
            mask_neg = (zL <= 0).astype(zL.dtype)
            self.layers[-1]._grad_alpha += (delta * zL * mask_neg)

        
        if not self.decoupled_weight_decay:
            for i, layer in enumerate(self.layers):
                if not hasattr(layer, "weights"):
                    continue
                if layer.kernel_regularizer is not None:
                    new_weights[i] += layer.kernel_regularizer.grad(layer.weights)
                if layer.bias_regularizer is not None:
                    new_biases[i] += layer.bias_regularizer.grad(layer.biases)

        for l in range(2, self.size + 1):
            lyr = self.layers[-l]
            zw = output[-l]

            if hasattr(self.layers[-l+1], "weights"):
                delta = self.layers[-l+1].weights.T @ delta
            elif isinstance(self.layers[-l+1], Dropout):
                delta = self.layers[-l+1].backward(delta)


            if getattr(lyr, "activity_regularizer", None) is not None:
                delta += lyr.activity_regularizer.grad(z[-l])


            if lyr.activation == "prelu":
                act_prime = dprelu(zw, lyr.alpha)
                mask_neg = (zw <= 0).astype(zw.dtype)
                lyr._grad_alpha += delta * zw * mask_neg
            elif lyr.activation in ACT_DERIVATIVE:
                act_prime = ACT_DERIVATIVE[lyr.activation](zw)
            else:
                act_prime = np.ones_like(zw)

            delta = delta * act_prime

            if hasattr(lyr, "weights"):
                a_prev = z[-l-1]
                new_weights[-l] = delta @ a_prev.T
                new_biases[-l] = delta
                
        
        return (new_weights, new_biases)




        
class Metrics():

    def __init__(self, metrics, average="micro"):
        self.metrics = metrics
        self.average = average
        self.metric_values = {metric: [] for metric in self.metrics}

    @staticmethod
    def _ensure_numeric_array(x, name):
        if isinstance(x, Metrics):
            raise TypeError(f"{name} is a Metrics instance, not an array. "
                            f"Did you pass the wrong variable?")
        
        x = np.asarray(x)
        if x.dtype == object:
            raise TypeError(f"{name} has dtype=object; contains non-numeric values.")
        return x

    @staticmethod
    def _to_labels(x):
        x = Metrics._ensure_numeric_array(x, "labels/probs")

        if x.ndim == 0:
            if np.issubdtype(x.dtype, np.floating):
                return np.array([1 if x >= 0.5 else 0], dtype=int)
            return np.array([int(x)], dtype=int)
        if x.ndim == 1:

            if np.issubdtype(x.dtype, np.floating):
                return (x >= 0.5).astype(int)
            
            return x.astype(int)
        
        if x.ndim == 2 and x.shape[1] == 1:
            col = x[:, 0]
            if np.issubdtype(col.dtype, np.floating):
                return (col >= 0.5).astype(int)
            return col.astype(int)
        
        if x.ndim == 2:
            return np.argmax(x, axis=1).astype(int)
        
        raise ValueError(f"_to_labels: unsupported shape {x.shape}")
    
    @staticmethod
    def _class_stats(y_true, y_predictions, num_classes=None):
        y_true = Metrics._to_labels(y_true)
        y_predictions = Metrics._to_labels(y_predictions)
        if num_classes is None:
            num_classes = int(max(y_true.max(), y_predictions.max())) + 1
        
        TP = np.zeros(num_classes, dtype=np.int64)
        FP = np.zeros(num_classes, dtype=np.int64)
        FN = np.zeros(num_classes, dtype=np.int64)

        for c in range(num_classes):
            TP[c] = np.sum((y_predictions == c) & (y_true == c))
            FP[c] = np.sum((y_predictions == c) & (y_true != c))
            FN[c] = np.sum((y_predictions != c) & (y_true == c))
        return TP, FP, FN
    
    @staticmethod
    def _precision_recall_f1_from_counts(TP, FP, FN, average="micro"):
        eps = 1e-12

        if average == "micro":
            tp = TP.sum()
            fp = FP.sum()
            fn = FN.sum()
            p = tp / (tp + fp + eps)
            r = tp / (tp + fn + eps)
            f1 = 2 * p * r / (p + r + eps)
            return float(p), float(r), float(f1)
        
        p_c = TP / (TP + FP + eps)
        r_c = TP / (TP + FN + eps)
        f1_c = 2 * p_c * r_c / (p_c + r_c + eps)

        if average == "macro":
            return float(np.mean(p_c)), float(np.mean(r_c)), float(np.mean(f1_c))
        
        elif average == "weighted":
            support = TP + FN
            w = support / (support.sum() + eps)
            return (float(np.sum(w * p_c)), float(np.sum(w * r_c)), float(np.sum(w * f1_c)))
        else:
            raise ValueError("average must be 'micro', 'macro', or 'weighted'")

    
    
    def calculate(self, metric_name, input_data, labels, **kwargs):

        input_data = self._ensure_numeric_array(input_data, "input_data")
        labels = self._ensure_numeric_array(labels, "labels")
        if metric_name == "accuracy":
            return self.accuracy(input_data, labels)
        elif metric_name in ("precision", "recall", "f1_score"):
            avg = kwargs.get("average", self.average)
            p, r, f1 = self._prf(input_data, labels, average=avg)
            return {"precision": p, "recall": r, "f1_score": f1}[metric_name]
        else:
            raise ValueError(f"Metric '{metric_name}' not supported.")

    @staticmethod
    def accuracy(input_data, labels):
        """
        input_data: either probabilities (N, C) or predicted class indices (N,)
        labels:     either one-hot (N, C) or class indices (N,)
        """
        y_predicted = Metrics._to_labels(input_data)
        y_true = Metrics._to_labels(labels)

        return float(np.mean(y_predicted == y_true))
    
    def _prf(self, input_data, labels, average=None):
        if average is None:
            average = self.average
        y_predicted = input_data
        y_true = labels
        TP, FP, FN = self._class_stats(y_true, y_predicted)
        return self._precision_recall_f1_from_counts(TP, FP, FN, average=average)
    

    def evaluation(self, **kwargs):
        for metric_name in self.metrics:
            if metric_name in kwargs:
                self.metric_values[metric_name].append(kwargs[metric_name])


class Optimizer():

    def __init__(self, optimizer, **kwargs):
        self.optimizer = optimizer

        self.t = 0

        self.momentum = kwargs.get("momentum", 0.9)
        self.beta = kwargs.get("beta", 0.9)
        self.beta1 = kwargs.get("beta1", 0.9)
        self.beta2 = kwargs.get("beta2", 0.999)
        self.eps = kwargs.get("eps", 1e-8)
        self.weight_decay = kwargs.get("weight_decay", 1e-4)
        self.decay_alpha = kwargs.get("decay_alpha", False)

        self.nu1 = kwargs.get("nu1", 0.7)
        self.nu2 = kwargs.get("nu2", 1.0)

        self.clip_norm = kwargs.get("clip_norm", None)
        self.clip_value = kwargs.get("clip_value", None)
        

        self.vel_w = None
        self.vel_b = None
        self.cache_w = None
        self.cache_b = None
        self.m_w = None
        self.m_b = None
        self.v_w = None
        self.v_b = None

        self.vel_a = None
        self.cache_a = None
        self.m_a = None
        self.v_a = None

    
    def _ensure_state(self, model):
        L = len(model.layers)


        def alpha_like(fill=0.0):
            arr = []
            for l in model.layers:
                if getattr(l, "activation", None) == "prelu":
                    arr.append(np.full_like(l.alpha, fill))
                else:
                    arr.append(np.zeros((1,1), dtype=float))
            return arr
        if self.optimizer == "sgd_momentum":

            if self.vel_w is None or len(self.vel_w) != L:
                self.vel_w = [np.zeros_like(l.weights) for l in model.layers]
                self.vel_b = [np.zeros_like(l.biases) for l in model.layers]
            if self.vel_a is None or len(self.vel_a) != L:
                self.vel_a = alpha_like(0.0)

        elif self.optimizer == "rmsprop":

            if self.cache_w is None or len(self.cache_w) != L:
                self.cache_w = [np.zeros_like(l.weights) for l in model.layers]
                self.cache_b = [np.zeros_like(l.biases) for l in model.layers]
            if self.cache_a is None or len(self.cache_a) != L:
                self.cache_a = alpha_like(0.0)

        elif self.optimizer in ("adam", "adamw", "qhadam"):
            
            if self.m_w is None or len(self.m_w) != L:
                self.m_w = [np.zeros_like(l.weights) for l in model.layers]
                self.m_b = [np.zeros_like(l.biases) for l in model.layers]
                self.v_w = [np.zeros_like(l.weights) for l in model.layers]
                self.v_b = [np.zeros_like(l.biases) for l in model.layers]
            if self.m_a is None or len(self.m_a) != L:
                self.m_a = alpha_like(0.0)
                self.v_a = alpha_like(0.0)


    def _clip_value_(self, grads, clip_value):
        if clip_value is None:
            return grads
        for g in grads:
            if g is None:
                continue 
            np.clip(g, -clip_value, clip_value, out=g)
        return grads
    
    def _clip_global_norm_(self, grads, clip_norm, eps=1e-12):
        if clip_norm is None:
            return grads
        
        tensors = [g for g in grads if g is not None]
        if not tensors:
            return grads
        
        total_sq = 0.0
        for g in grads:
            total_sq += float(np.sum(g * g))
        total_norm = np.sqrt(total_sq + eps)
        if total_norm > clip_norm:
            scale = clip_norm / (total_norm + eps)
            for g in grads:
                g *= scale
        return grads
    
    def _apply_clipping(self, gw, gb, ga):
        
        if self.clip_value is not None:
            self._clip_value_(gw, self.clip_value)
            self._clip_value_(gb, self.clip_value)
            self._clip_value_(ga, self.clip_value)
        if self.clip_norm is not None:
            all_grads = gw + gb + ga
            self._clip_global_norm_(all_grads, self.clip_norm)
       



    
    
    def optimize(self, model, mini_batch, learning_rate, new_weights, new_biases):

        m = max(1, len(mini_batch))
        
        gw = [None if nw is None else (nw / m) for nw in new_weights]
        gb = [None if nb is None else (nb / m) for nb in new_biases]

        ga = []
        for l in model.layers:
            if getattr(l, "activation", None) == "prelu":
                ga.append(l._grad_alpha / m)
            else:
                ga.append(None)

        self._apply_clipping(gw, gb, ga)

        opt = self.optimizer


        if opt == "adam":
            self._ensure_state(model)
            self.adam_optimizer(model, learning_rate, gw, gb, ga)
        
        elif opt == "adamw":
            self._ensure_state(model)
            self.adamw_optimizer(model, learning_rate, gw, gb, ga)
        
        elif opt == "qhadam":
            self._ensure_state(model)
            self.quasi_hyperbolic_adam_omptimizer(model, learning_rate, gw, gb, ga)

        elif opt == "sgd":
            self.SGD(model, learning_rate, gw, gb, ga)
        
        elif opt == "sgd_momentum":
            self._ensure_state(model)
            self.SGD_momentum(model, learning_rate, gw, gb, ga)
        
        elif opt == "rmsprop":
            self._ensure_state(model)
            self.rms_prop(model, learning_rate, gw, gb, ga)
        
    def SGD(self, model, learning_rate, new_weights, new_biases, new_alpha):

        for i, (layer, nw, nb, na) in enumerate(zip(model.layers, new_weights, new_biases, new_alpha)):

            if nw is None:
                continue
            if nb is None:
                raise RuntimeError("Bias grad is None while weight grad is not; gradient packing mismatch.")
           
            layer.weights -= (learning_rate)*nw
         
            layer.biases -= (learning_rate)*nb

            if getattr(layer, "activation", None) == "prelu" and na is not None:
                layer.alpha -= learning_rate * na

    def adam_optimizer(self, model, learning_rate, new_weights, new_biases, new_alpha):

        beta1, beta2, eps = self.beta1, self.beta2, self.eps

        self.t += 1

        for i, (layer, nw, nb, na) in enumerate(zip(model.layers, new_weights, new_biases, new_alpha)):

            if nw is None:
                continue
            if nb is None:
                raise RuntimeError("Bias grad is None while weight grad is not; gradient packing mismatch.")
            self.m_w[i] = self.m_w[i] * beta1 + (1 - beta1) * nw
            self.m_b[i] = self.m_b[i] * beta1 + (1 - beta1) * nb

            self.v_w[i] = self.v_w[i] * beta2 + (1 - beta2) * (nw * nw)
            self.v_b[i] = self.v_b[i] * beta2 + (1 - beta2) * (nb * nb)

            mwbias = self.m_w[i] / (1 - beta1 ** self.t)
            mbbias = self.m_b[i] / (1 - beta1 ** self.t)

            vwbias = self.v_w[i] / (1 - beta2 ** self.t)
            vbbias = self.v_b[i] / (1 - beta2 ** self.t)

            layer.weights -= learning_rate * mwbias  / (np.sqrt(vwbias) + eps)
            layer.biases -= learning_rate * mbbias / (np.sqrt(vbbias) + eps)

            if getattr(layer, "activation", None) == "prelu" and na is not None:
                self.m_a[i] = beta1 * self.m_a[i] + (1 - beta1) * na
                self.v_a[i] = beta2 * self.v_a[i] + (1 - beta2) * (na * na)
                mabias = self.m_a[i] / (1 - beta1 ** self.t)
                vabias = self.v_a[i] / (1 - beta2 ** self.t)
                layer.alpha -= learning_rate * mabias / (np.sqrt(vabias) + eps)

    def rms_prop(self, model, learning_rate, new_weights, new_biases, new_alpha):

        beta, eps = self.beta, self.eps

        for i, (layer, nw, nb, na) in enumerate(zip(model.layers, new_weights, new_biases, new_alpha)):

            if nw is None:
                continue
            if nb is None:
                raise RuntimeError("Bias grad is None while weight grad is not; gradient packing mismatch.")
            self.cache_w[i] = beta * self.cache_w[i] + (1 - beta) * (nw * nw)
            self.cache_b[i] = beta * self.cache_b[i] + (1 - beta) * (nb * nb)

            layer.weights -= learning_rate * nw / (np.sqrt(self.cache_w[i]) + eps)
            layer.biases -= learning_rate * nb / (np.sqrt(self.cache_b[i]) + eps)
            if getattr(layer, "activation", None) == "prelu" and na is not None:
                self.cache_a[i] = beta * self.cache_a[i] + (1 - beta) * (na * na)
                layer.alpha -= learning_rate * na / (np.sqrt(self.cache_a[i]) + eps)

    def SGD_momentum(self, model, learning_rate, new_weights, new_biases, new_alpha):

        mu = self.momentum

        for i, (layer, nw, nb, na) in enumerate(zip(model.layers, new_weights, new_biases, new_alpha)):

            if nw is None:
                continue
            if nb is None:
                raise RuntimeError("Bias grad is None while weight grad is not; gradient packing mismatch.")
            self.vel_w[i] = mu * self.vel_w[i] + (learning_rate) * nw
            self.vel_b[i] = mu * self.vel_b[i] + (learning_rate) * nb
            
            layer.weights -= self.vel_w[i]

            layer.biases -= self.vel_b[i]

            if getattr(layer, "activation", None) == "prelu" and na is not None:
                self.vel_a[i] = mu * self.vel_a[i] + (learning_rate) * na
                layer.alpha -= self.vel_a[i]

    def adamw_optimizer(self, model, learning_rate, new_weights, new_biases, new_alpha):
        
        beta1, beta2, eps = self.beta1, self.beta2, self.eps

        wd = self.weight_decay

        self.t += 1

        for i, (layer, nw, nb, na) in enumerate(zip(model.layers, new_weights, new_biases, new_alpha)):

            if nw is None:
                continue
            if nb is None:
                raise RuntimeError("Bias grad is None while weight grad is not; gradient packing mismatch.")
            self.m_w[i] = self.m_w[i] * beta1 + (1 - beta1) * nw
            self.m_b[i] = self.m_b[i] * beta1 + (1 - beta1) * nb

            self.v_w[i] = self.v_w[i] * beta2 + (1 - beta2) * (nw * nw)
            self.v_b[i] = self.v_b[i] * beta2 + (1 - beta2) * (nb * nb)

            mwbias = self.m_w[i] / (1 - beta1 ** self.t)
            mbbias = self.m_b[i] / (1 - beta1 ** self.t)

            vwbias = self.v_w[i] / (1 - beta2 ** self.t)
            vbbias = self.v_b[i] / (1 - beta2 ** self.t)

            step_w = learning_rate * mwbias / (np.sqrt(vwbias) + eps)
            step_b = learning_rate * mbbias / (np.sqrt(vbbias) + eps)

            layer.weights -= step_w + learning_rate * wd * layer.weights
            layer.biases -= step_b

            if getattr(layer, "activation", None) == "prelu" and na is not None:
                self.m_a[i] = beta1 * self.m_a[i] + (1 - beta1) * na
                self.v_a[i] = beta2 * self.v_a[i] + (1 - beta2) * (na * na)
                mabias = self.m_a[i] / (1 - beta1 ** self.t)
                vabias = self.v_a[i] / (1 - beta2 ** self.t)
                step_a = learning_rate * mabias / (np.sqrt(vabias) + eps)
                if self.decay_alpha:
                    layer.alpha -= step_a + learning_rate * wd * layer.alpha
                else:
                  layer.alpha -= step_a
    def quasi_hyperbolic_adam_omptimizer(self, model, learning_rate, new_weights, new_biases, new_alpha):
        
        beta1, beta2, eps = self.beta1, self.beta2, self.eps

        self.t += 1

        nu1, nu2 = self.nu1, self.nu2

        for i, (layer, nw, nb, na) in enumerate(zip(model.layers, new_weights, new_biases, new_alpha)):

            if nw is None:
                continue
            if nb is None:
                raise RuntimeError("Bias grad is None while weight grad is not; gradient packing mismatch.")
            self.m_w[i] = self.m_w[i] * beta1 + (1 - beta1) * nw
            self.m_b[i] = self.m_b[i] * beta1 + (1 - beta1) * nb

            self.v_w[i] = self.v_w[i] * beta2 + (1 - beta2) * (nw * nw)
            self.v_b[i] = self.v_b[i] * beta2 + (1 - beta2) * (nb * nb)

            mwbias = self.m_w[i] / (1 - beta1 ** self.t)
            mbbias = self.m_b[i] / (1 - beta1 ** self.t)

            vwbias = self.v_w[i] / (1 - beta2 ** self.t)
            vbbias = self.v_b[i] / (1 - beta2 ** self.t)

            num_w = (1 - nu1) * nw + nu1 * mwbias
            num_b = (1 - nu1) * nb + nu1 * mbbias
            den_w = np.sqrt((1 - nu2) * (nw * nw) + nu2 * vwbias) + eps
            den_b = np.sqrt((1 - nu2) * (nb * nb) + nu2 * vbbias) + eps

            layer.weights -= learning_rate * (num_w/ den_w)
            layer.biases -= learning_rate * (num_b / den_b)

            if getattr(layer, "activation", None) == "prelu" and na is not None:
                self.m_a[i] = beta1 * self.m_a[i] + (1 - beta1) * na
                self.v_a[i] = beta2 * self.v_a[i] + (1 - beta2) * (na * na)
                mabias = self.m_a[i] / (1 - beta1 ** self.t)
                vabias = self.v_a[i] / (1 - beta2 ** self.t)
                num_a = (1 - nu1) * na + nu1 * mabias
                den_a = np.sqrt((1 - nu2) * (na * na) + nu2 * vabias) + eps
                layer.alpha -= learning_rate * (num_a / den_a)

  




