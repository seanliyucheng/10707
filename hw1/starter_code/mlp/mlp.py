"""
Spring 2026, 10-707
Assignment-1

MLP Implementation

IMPORTANT:
    DO NOT change any function signatures
"""

import os
import numpy as np
import matplotlib.pyplot as plt

def random_weight_init(input, output):
    """
    Initializes random weight vector

    :param input: input dimension
    :param output: output dimension
    :return: (output x input) matrix with random weights 
    """
    b = np.sqrt(6) / np.sqrt(input + output)
    return np.random.uniform(-b, b, (output, input))

def zeros_bias_init(outd):
    """
    Initializes zero bias vector

    :param output: output dimension
    :return: (output x 1) matrix with zeros 
    """
    return np.zeros((outd, 1))

def labels2onehot(labels):
    """
    Returns one-hot representation of labels

    :param labels: list/vector of labels
    :return: (len(labels) x 12) one-hot matrix
    """
    return np.array([[i==lab for i in range(12)] for lab in labels])


class Transform:
    """
    This is the base class. You do not need to change anything.
    All functions to be implemented are marked with TODO.

    Read the comments in this class carefully.
    """
    def __init__(self):
        """
        Initialize any parameters (weights, biases, etc.)
        """
        pass

    def forward(self, x):
        """
        Function for forward pass

        :param x: input matrix (passed as column vectors)
        :return: Transform(x)
        """
        pass

    def backward(self, grad_wrt_out):
        """
        Function for backward pass (does NOT apply gradient)

        :param grad_wrt_out:
            gradient matrix from next Transform (i.e. next layer in forward pass)
        :return: grad_wrt_x (which will be grad_wrt_out for previous Transform)

        NOTE:
        In this function, we accumulate and save the gradient values instead
        of assigning the gradient values.
        
        This allows us to call forward and backward multiple times while
        only updating the parameters once.

        We will apply the gradients in step().
        """
        pass

    def step(self):
        """
        Function for applying gradient accumulated from backward()

        NOTE:
        This function should update the parameters initialized in __init__()
        """
        pass

    def zerograd(self):
        """
        Function for reseting the graduents. Usually called before backward().
        """
        pass


class LeakyReLU(Transform):
    """
    Implement this class

    LeakyReLU non-linearity, combined with dropout
    IMPORTANT the Autograder assumes these function signatures
    """
    def __init__(self, alpha, dropout_probability=0):
        """
        :param dropout_probability: dropout probability
        """
        Transform.__init__(self)
        self.alpha = alpha
        self.dropout_probability = dropout_probability
        self.x = None
        self.mask = None
        self.train = True

    def forward(self, x, train=True):
        """
        :param x: (indim, batch_size) input matrix
        :param train: optional param indicating training

        :return: (indim, batch_size) output matrix

        NOTE: (IMPORTANT!!!)
        Call np.random.uniform(0, 1, x.shape) exactly once in this function.
        The behavior of this function should change wrt the train param.

        Hint: you may find np.where useful for this.
        """
        self.x = x
        self.train = train
        rand = np.random.uniform(0, 1, x.shape)
        out = np.where(x >= 0, x, self.alpha * x)
        if train:
            self.mask = (rand >= self.dropout_probability).astype(x.dtype)
            return out * self.mask
        self.mask = None
        return out * (1 - self.dropout_probability)

    def backward(self, grad_wrt_out):
        """
        :param grad_wrt_out:
            (outdim, batch_size) gradient matrix from previous Transform
        
        Hint: you may find np.where useful for this
        """
        grad = np.where(self.x > 0, 1.0, self.alpha)
        grad_wrt_x = grad_wrt_out * grad
        if self.train:
            return grad_wrt_x * self.mask
        return grad_wrt_x * (1 - self.dropout_probability)
                
class LinearMap(Transform):
    """
    Implement this class

    NOTE:
    For consistency, please use random_weight_init() and zero_bias_init()
    given at the top for initialization
    """
    def __init__(self, indim, outdim, alpha=0, lr=0.01):
        """
        :param indim: input dimension
        :param outdim: output dimension
        :param alpha: momentum update param
        :param lr: learning rate
        """
        Transform.__init__(self)
        self.indim = indim
        self.outdim = outdim
        self.alpha = alpha
        self.lr = lr
        self.W = random_weight_init(indim, outdim)
        self.b = zeros_bias_init(outdim)
        self.x = None
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.vW = np.zeros_like(self.W)
        self.vb = np.zeros_like(self.b)
    
    def forward(self, x):
        """
        :param x: (indim, batch_size) input matrix
        :return: (outdim, batch_size) output matrix
        """
        self.x = x
        return self.W @ x + self.b

    def backward(self, grad_wrt_out):
        """
        :param grad_wrt_out:
            (outdim, batch_size) gradient matrix from next Transform
        :return grad_wrt_x:
            (indim, batch_size) gradient matrix for previous Transform

        NOTE:
        Your backward call should accumulate gradients.
        """
        self.dW += grad_wrt_out @ self.x.T
        self.db += np.sum(grad_wrt_out, axis=1, keepdims=True)
        return self.W.T @ grad_wrt_out

    def step(self):
        """
        Apply gradients calculated by backward() to update the parameters
        
        NOTE:
        Make sure your gradient step takes into account momentum.
        Use alpha as the momentum parameter.
        """
        self.vW = self.alpha * self.vW - self.lr * self.dW
        self.vb = self.alpha * self.vb - self.lr * self.db
        self.W += self.vW
        self.b += self.vb

    def zerograd(self):
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def getW(self):
        """
        :return: (outdim, indim), i.e. W shape
        """
        return self.W

    def getb(self):
        """
        :return: (outdim, 1), i.e. b shape
        """
        return self.b

    def loadparams(self, w, b):
        """
        Load parameters of linear layer (for autograder)

        :param w: weight matrix
        :param b: bias matrix
        """
        self.W = w
        self.b = b
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.vW = np.zeros_like(self.W)
        self.vb = np.zeros_like(self.b)

class SoftmaxCrossEntropyLoss:
    """
    Implement this class
    """
    
    def __init__(self):
        self.logits = None
        self.labels = None

    def forward(self, logits, labels):
        """
        :param logits:
            (num_classes, batch_size) matrix of pre-softmax scores
        :param labels:
            (num_classes, batch_size) matrix of true labels of given inputs
        
        :return: loss as scalar
            (your loss should be the mean value over the batch)

        NOTE:
        This means both the logits and labels are one-hot encoded
        """
        self.logits = logits
        self.labels = labels
        max_logits = np.max(logits, axis=0, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / np.sum(exp_logits, axis=0, keepdims=True)
        self.probs = probs
        loss = -np.sum(labels * np.log(probs)) / logits.shape[1]
        return loss
        
    def backward(self):
        """
        :return: (num_classes, batch_size) gradient matrix

        NOTE:
        Don't forget to divide by batch_size because your loss is a mean
        """
        batch_size = self.logits.shape[1]
        return (self.probs - self.labels) / batch_size

    def getAccu(self):
        """
        Return accuracy here (as you wish).
        This part is not autograded.
        """
        if self.logits is None or self.labels is None:
            return 0
        preds = np.argmax(self.logits, axis=0)
        gold = np.argmax(self.labels, axis=0)
        return np.mean(preds == gold)

class SingleLayerMLP(Transform):
    """
    Implement this class
    """
    def __init__(self, indim, outdim, hiddenlayer=100,
                 alpha=0.1, leakyReluAlpha=0.1, dropout_probability=0, lr=0.01):
        """
        :param indim: input dimension
        :param outdim: output dimension
        :param hiddenlayer: hidden layer dimension
        :param alpha: momentum update param
        :param leakyReluAlpha: leaky relu alpha param
        :param dropout_probability: dropout probability
        :param lr: learning rate
        Please use the default values of leakyReluAlpha and dropout_probability for the autograder
        """
        Transform.__init__(self)
        self.linear1 = LinearMap(indim, hiddenlayer, alpha=alpha, lr=lr)
        self.activation = LeakyReLU(leakyReluAlpha, dropout_probability)
        self.linear2 = LinearMap(hiddenlayer, outdim, alpha=alpha, lr=lr)

    def forward(self, x, train=True):
        """
        :param x: (indim, batch_size) input matrix
        :param train: optional param indicating training
        """
        out = self.linear1.forward(x)
        out = self.activation.forward(out, train=train)
        out = self.linear2.forward(out)
        return out

    def backward(self, grad_wrt_out):
        """
        :param grad_wrt_out:
            (outdim, batch_size) gradient matrix from next Transform
        :return grad_wrt_x:
            (indim, batch_size) gradient matrix for previous Transform
        """
        grad = self.linear2.backward(grad_wrt_out)
        grad = self.activation.backward(grad)
        grad = self.linear1.backward(grad)
        return grad

    def step(self):
        self.linear1.step()
        self.linear2.step()

    def zerograd(self):
        self.linear1.zerograd()
        self.linear2.zerograd()

    def loadparams(self, Ws, bs):
        """
        Load parameters (for autograder)

        :param Ws: weights array list, first layer first
            e.g., Ws may be [LinearMap1.W, LinearMap2.W]
        :param bs: biases array list, first layer first
            e.g., Ws may be [LinearMap1.b, LinearMap2.b]
        
        NOTE:
        Use LinearMap.loadparams() to implement this.
        """
        self.linear1.loadparams(Ws[0], bs[0])
        self.linear2.loadparams(Ws[1], bs[1])

    def getWs(self):
        """
        Return the weights for each layer, according to description in loadparams()
        e.g., Ws may be [LinearMap1.W, LinearMap2.W]
        """
        return [self.linear1.getW(), self.linear2.getW()]

    def getbs(self):
        """
        Return the biases for each layer, according to description in loadparams()
        e.g., bs may be [LinearMap1.b, LinearMap2.b]
        """
        return [self.linear1.getb(), self.linear2.getb()]


class TwoLayerMLP(Transform):
    """
    Implement this class
    Everything similar to SingleLayerMLP
    """
    def __init__(self, indim, outdim, hiddenlayers=[100,100],
                 alpha=0.1, leakyReluAlpha=0.1, dropout_probability=0, lr=0.01):
        """
        :param indim: input dimension
        :param outdim: output dimension
        :param hiddenlayers: hidden layers 1 and 2 dimensions
        :param alpha: momentum update param
        :param leakyReluAlpha: leaky relu alpha
        :param dropout_probability: dropout probability
        :param lr: learning rate
        Please use the default values of leakyReluAlpha and dropout_probability for the autograder
        """
        Transform.__init__(self)
        hidden1, hidden2 = hiddenlayers
        self.linear1 = LinearMap(indim, hidden1, alpha=alpha, lr=lr)
        self.activation1 = LeakyReLU(leakyReluAlpha, dropout_probability)
        self.linear2 = LinearMap(hidden1, hidden2, alpha=alpha, lr=lr)
        self.activation2 = LeakyReLU(leakyReluAlpha, dropout_probability)
        self.linear3 = LinearMap(hidden2, outdim, alpha=alpha, lr=lr)

    def forward(self, x, train=True):
        """
        :param x: (indim, batch_size) input matrix
        :param train: optional param indicating training
        """
        out = self.linear1.forward(x)
        out = self.activation1.forward(out, train=train)
        out = self.linear2.forward(out)
        out = self.activation2.forward(out, train=train)
        out = self.linear3.forward(out)
        return out

    def backward(self, grad_wrt_out):
        """
        :param grad_wrt_out:
            (outdim, batch_size) gradient matrix from next Transform
        :return grad_wrt_x:
            (indim, batch_size) gradient matrix for previous Transform
        """
        grad = self.linear3.backward(grad_wrt_out)
        grad = self.activation2.backward(grad)
        grad = self.linear2.backward(grad)
        grad = self.activation1.backward(grad)
        grad = self.linear1.backward(grad)
        return grad

    def step(self):
        self.linear1.step()
        self.linear2.step()
        self.linear3.step()

    def zerograd(self):
        self.linear1.zerograd()
        self.linear2.zerograd()
        self.linear3.zerograd()

    def loadparams(self, Ws, bs):
        """
        Load parameters for autograder (follow similar steps to SingleLayerMLP)
        e.g. [LinearMap1.W, LinearMap2.W, ...]
        """
        self.linear1.loadparams(Ws[0], bs[0])
        self.linear2.loadparams(Ws[1], bs[1])
        self.linear3.loadparams(Ws[2], bs[2])

    def getWs(self):
        return [self.linear1.getW(), self.linear2.getW(), self.linear3.getW()]

    def getbs(self):
        return [self.linear1.getb(), self.linear2.getb(), self.linear3.getb()]

def run_single_layer_experiments():
    with np.load("../fashion_mnist.npz") as data:
        trainX = data["trainX"]
        testX = data["testX"]
        trainY = data["trainY"]
        testY = data["testY"]

    num_classes = 10
    batch_size = 32
    epochs = 250
    indim = 784

    configs = [
        [50, 0.0, 0.0, 0.001, "hidden=50, momentum=0, dropout=0"],
        [50, 0.5, 0.0, 0.001, "hidden=50, momentum=0.5, dropout=0"],
        [50, 0.5, 0.1, 0.001, "hidden=50, momentum=0.5, dropout=0.1"],
        [100, 0.5, 0.1, 0.001, "hidden=100, momentum=0.5, dropout=0.1"],
    ]

    results = []

    for hidden, alpha, dropout, lr, label in configs:
        model = SingleLayerMLP(
            indim=indim,
            outdim=num_classes,
            hiddenlayer=hidden,
            alpha=alpha,
            dropout_probability=dropout,
            lr=lr,
        )
        loss_fn = SoftmaxCrossEntropyLoss()

        train_loss = []
        test_loss = []
        train_acc = []
        test_acc = []

        n = trainX.shape[0]
        for _ in range(epochs):
            perm = np.random.permutation(n)
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                batch_idx = perm[start:end]
                xb = trainX[batch_idx].T
                yb = trainY[batch_idx]
                logits = model.forward(xb, train=True)
                labels = np.zeros((num_classes, yb.shape[0]), dtype=np.float64)
                labels[yb, np.arange(yb.shape[0])] = 1.0
                loss_fn.forward(logits, labels)
                model.zerograd()
                model.backward(loss_fn.backward())
                model.step()

            total_loss = 0.0
            total_correct = 0
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                xb = trainX[start:end].T
                yb = trainY[start:end]
                logits = model.forward(xb, train=False)
                labels = np.zeros((num_classes, yb.shape[0]), dtype=np.float64)
                labels[yb, np.arange(yb.shape[0])] = 1.0
                total_loss += loss_fn.forward(logits, labels) * (end - start)
                preds = np.argmax(logits, axis=0)
                total_correct += np.sum(preds == yb)
            train_loss.append(total_loss / n)
            train_acc.append(total_correct / n)

            total_loss = 0.0
            total_correct = 0
            n_test = testX.shape[0]
            for start in range(0, n_test, batch_size):
                end = min(start + batch_size, n_test)
                xb = testX[start:end].T
                yb = testY[start:end]
                logits = model.forward(xb, train=False)
                labels = np.zeros((num_classes, yb.shape[0]), dtype=np.float64)
                labels[yb, np.arange(yb.shape[0])] = 1.0
                total_loss += loss_fn.forward(logits, labels) * (end - start)
                preds = np.argmax(logits, axis=0)
                total_correct += np.sum(preds == yb)
            test_loss.append(total_loss / n_test)
            test_acc.append(total_correct / n_test)

        results.append(
            {
                "label": label,
                "train_loss": train_loss,
                "test_loss": test_loss,
                "train_acc": train_acc,
                "test_acc": test_acc,
            }
        )

    os.makedirs("plots", exist_ok=True)

    plt.figure()
    for res in results:
        plt.plot(res["train_loss"], label=res["label"])
    plt.xlabel("epoch")
    plt.ylabel("train loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("./plots/train_loss.png")
    plt.close()

    plt.figure()
    for res in results:
        plt.plot(res["test_loss"], label=res["label"])
    plt.xlabel("epoch")
    plt.ylabel("test loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("./plots/test_loss.png")
    plt.close()

    plt.figure()
    for res in results:
        plt.plot(res["train_acc"], label=res["label"])
    plt.xlabel("epoch")
    plt.ylabel("train accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("./plots/train_acc.png")
    plt.close()

    plt.figure()
    for res in results:
        plt.plot(res["test_acc"], label=res["label"])
    plt.xlabel("epoch")
    plt.ylabel("test accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("./plots/test_acc.png")
    plt.close()

def run_dropout_experiments():
    with np.load("../fashion_mnist.npz") as data:
        trainX = data["trainX"]
        testX = data["testX"]
        trainY = data["trainY"]
        testY = data["testY"]

    num_classes = 10
    batch_size = 32
    epochs = 250
    learning_rate = 0.001

    configs = [
        [0.0, "drop=0"],
        [0.1, "drop=0.1"],
        [0.5, "drop=0.5"],
    ]

    results = []

    for dropout, label in configs:
        model = TwoLayerMLP(
            indim=784,
            outdim=num_classes,
            hiddenlayers=[100, 100],
            alpha=0.0,
            dropout_probability=dropout,
            lr=learning_rate,
        )
        loss_fn = SoftmaxCrossEntropyLoss()

        train_loss = []
        test_loss = []
        train_acc = []
        test_acc = []

        n_train = trainX.shape[0]
        for _ in range(epochs):
            perm = np.random.permutation(n_train)
            for start in range(0, n_train, batch_size):
                end = min(start + batch_size, n_train)
                idx = perm[start:end]
                xb = trainX[idx].T
                yb = trainY[idx]
                logits = model.forward(xb, train=True)
                labels = np.zeros((num_classes, yb.shape[0]), dtype=np.float64)
                labels[yb, np.arange(yb.shape[0])] = 1.0
                loss_fn.forward(logits, labels)
                model.zerograd()
                model.backward(loss_fn.backward())
                model.step()

            total_loss = 0.0
            total_correct = 0
            for start in range(0, n_train, batch_size):
                end = min(start + batch_size, n_train)
                xb = trainX[start:end].T
                yb = trainY[start:end]
                logits = model.forward(xb, train=False)
                labels = np.zeros((num_classes, yb.shape[0]), dtype=np.float64)
                labels[yb, np.arange(yb.shape[0])] = 1.0
                total_loss += loss_fn.forward(logits, labels) * (end - start)
                preds = np.argmax(logits, axis=0)
                total_correct += np.sum(preds == yb)
            train_loss.append(total_loss / n_train)
            train_acc.append(total_correct / n_train)

            total_loss = 0.0
            total_correct = 0
            n_test = testX.shape[0]
            for start in range(0, n_test, batch_size):
                end = min(start + batch_size, n_test)
                xb = testX[start:end].T
                yb = testY[start:end]
                logits = model.forward(xb, train=False)
                labels = np.zeros((num_classes, yb.shape[0]), dtype=np.float64)
                labels[yb, np.arange(yb.shape[0])] = 1.0
                total_loss += loss_fn.forward(logits, labels) * (end - start)
                preds = np.argmax(logits, axis=0)
                total_correct += np.sum(preds == yb)
            test_loss.append(total_loss / n_test)
            test_acc.append(total_correct / n_test)

        results.append(
            {
                "label": label,
                "train_loss": train_loss,
                "test_loss": test_loss,
                "train_acc": train_acc,
                "test_acc": test_acc,
            }
        )

    os.makedirs("dropout_plots", exist_ok=True)

    plt.figure()
    for res in results:
        plt.plot(res["train_loss"], label=res["label"])
    plt.xlabel("epoch")
    plt.ylabel("train loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("dropout_plots/two_layer_train_loss.png")
    plt.close()

    plt.figure()
    for res in results:
        plt.plot(res["test_loss"], label=res["label"])
    plt.xlabel("epoch")
    plt.ylabel("test loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("dropout_plots/two_layer_test_loss.png")
    plt.close()

    plt.figure()
    for res in results:
        plt.plot(res["train_acc"], label=res["label"])
    plt.xlabel("epoch")
    plt.ylabel("train accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("dropout_plots/two_layer_train_acc.png")
    plt.close()

    plt.figure()
    for res in results:
        plt.plot(res["test_acc"], label=res["label"])
    plt.xlabel("epoch")
    plt.ylabel("test accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("dropout_plots/two_layer_test_acc.png")
    plt.close()


if __name__ == '__main__':
    """
    You can implement your training and testing loop here.
    You can also use a Jupyter notebook that imports this implementation.

    NOTE:
    You MUST use your class implementations to train the model and to get the results.
    
    DO NOT use PyTorch or Tensorflow get the results.
    
    The results generated using these libraries will be different as
    compared to your implementation.
    """
    run_single_layer_experiments()
    run_dropout_experiments()
