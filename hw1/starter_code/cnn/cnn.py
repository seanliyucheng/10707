"""
Spring 2026, 10-707
Assignment-1

CNN Implementation

IMPORTANT:
    DO NOT change any function signatures
"""

import os
import numpy as np
import im2col_helper
import pickle
import matplotlib.pyplot as plt

# Initialize linear layer weights and biases
def random_weight_init(input, output):
    """
    Initializes random weight vector

    :param input: input dimension
    :param output: output dimension
    :return: (output x input) matrix with random weights 
    """
    b = np.sqrt(6) / np.sqrt(input + output)
    return np.random.uniform(-b, b, (output, input))

def im2col(X, k_height, k_width, padding=1, stride=1):
    """
    Construct the im2col matrix of intput feature map X.
    X: 4D tensor of shape [N, C, H, W], input feature map
    k_height, k_width: height and width of convolution kernel
    return a 2D array of shape (C*k_height*k_width, H_out * W_out * N)
    The axes ordering need to be (C, k_height, k_width, H_out, W_out, N) here, while in
    reality it can be other ways if it weren't for autograding tests.
    
    Note: You must implement im2col yourself. If you use any functions from im2col_helper, you will lose 20 points on this assignment.
    """
    N, C, H, W = X.shape
    H_padded = H + 2 * padding
    W_padded = W + 2 * padding
    H_out = (H_padded - k_height) // stride + 1
    W_out = (W_padded - k_width) // stride + 1

    X_padded = np.pad(
        X, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode="constant"
    )

    i0 = np.repeat(np.arange(k_height), k_width)
    i0 = np.tile(i0, C)
    j0 = np.tile(np.arange(k_width), k_height)
    j0 = np.tile(j0, C)
    k = np.repeat(np.arange(C), k_height * k_width)

    i1 = stride * np.repeat(np.arange(H_out), W_out)
    j1 = stride * np.tile(np.arange(W_out), H_out)

    i = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)
    k = k.reshape(-1, 1)

    cols = X_padded[:, k, i, j]
    cols = cols.transpose(1, 2, 0).reshape(C * k_height * k_width, -1)
    return cols


def im2col_bw(grad_X_col, X_shape, k_height, k_width, padding=1, stride=1):
    """
    Map gradient w.r.t. im2col output back to the feature map.
    grad_X_col: a 2D array
    return X_grad as a 4D array in X_shape

    Note: You must implement im2col yourself. If you use any functions from im2col_helper, you will lose 20 points on this assignment.
    """
    N, C, H, W = X_shape
    H_padded = H + 2 * padding
    W_padded = W + 2 * padding
    H_out = (H_padded - k_height) // stride + 1
    W_out = (W_padded - k_width) // stride + 1

    i0 = np.repeat(np.arange(k_height), k_width)
    i0 = np.tile(i0, C)
    j0 = np.tile(np.arange(k_width), k_height)
    j0 = np.tile(j0, C)
    k = np.repeat(np.arange(C), k_height * k_width)

    i1 = stride * np.repeat(np.arange(H_out), W_out)
    j1 = stride * np.tile(np.arange(W_out), H_out)

    i = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)
    k = k.reshape(-1, 1)

    grad_X_padded = np.zeros((N, C, H_padded, W_padded), dtype=grad_X_col.dtype)
    cols = grad_X_col.reshape(C * k_height * k_width, H_out * W_out, N)
    cols = cols.transpose(2, 0, 1)

    for n in range(N):
        np.add.at(grad_X_padded[n], (k, i, j), cols[n])

    if padding == 0:
        return grad_X_padded
    return grad_X_padded[:, :, padding:-padding, padding:-padding]


class Transform:
    """
    This is the base class. You do not need to change anything.
    Read the comments in this class carefully.
    """

    def __init__(self):
        """
        Initialize any parameters
        """
        pass

    def forward(self, x):
        """
        x should be passed as column vectors
        """
        pass

    def backward(self, grad_wrt_out):
        """
        Note: we are not going to be accumulating gradients (where in hw1 we did)
        In each forward and backward pass, the gradients will be replaced.
        Therefore, there is no need to call on zero_grad().
        This is functionally the same as hw1 given that there is a step along the optimizer in each call of forward, backward, step
        Read comments in each class to see what to return.
        """
        pass

    def update(self, learning_rate, momentum_coeff):
        """
        Apply gradients to update the parameters
        """
        pass


class LeakyReLU(Transform):
    """
    Implement this class. 
    
    Feel free to use the code from HW1. 
    NOTE: We are not using the dropout_probability parameter in this assignment.
    """
    def __init__(self, alpha):
        
        Transform.__init__(self)
        self.alpha = alpha
        self.x = None

    def forward(self, x, train=True):
        """
        :param x: input matrix
        :param train: optional param indicating training

        :return: output matrix

        NOTE: (IMPORTANT!!!)
        Call np.random.uniform(0, 1, x.shape) exactly once in this function.
        The behavior of this function should change wrt the train param.

        Hint: you may find np.where useful for this.
        """
        self.x = x
        if train:
            np.random.uniform(0, 1, x.shape)
        return np.where(x >= 0, x, self.alpha * x)

    def backward(self, grad_wrt_out):
        """
        :param grad_wrt_out: gradient matrix from previous Transform
        """
        grad = np.where(self.x > 0, 1.0, self.alpha)
        return grad_wrt_out * grad

class Flatten(Transform):
    """
    Implement this class
    """

    def forward(self, x):
        """
        returns Flatten(x)
        """
        self.input_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dloss):
        """
        dLoss is the gradients wrt the output of Flatten
        returns gradients wrt the input to Flatten
        """
        return dloss.reshape(self.input_shape)


class Conv(Transform):
    """
    Implement this class - Convolution Layer
    """

    def __init__(self, input_shape, filter_shape, rand_seed=None):
        """
        input_shape is a tuple: (channels, height, width)
        filter_shape is a tuple: (num of filters, filter height, filter width)
        weights shape (number of filters, number of input channels, filter height, filter width)
        Use Xavier initialization for weights, as instructed on handout
        Initialze biases as an array of zeros in shape of (num of filters, 1)
        """
        if rand_seed is not None:
            np.random.seed(rand_seed)
        self.C, self.H, self.Width = input_shape
        self.num_filters, self.k_height, self.k_width = filter_shape
        bound = np.sqrt(6 / ((self.num_filters + self.C) * self.k_height * self.k_width))
        self.W = np.random.uniform(
            -bound, bound, (self.num_filters, self.C, self.k_height, self.k_width)
        )
        self.b = np.zeros((self.num_filters, 1))
        self.vW = np.zeros_like(self.W)
        self.vb = np.zeros_like(self.b)
        self.X = None
        self.X_col = None
        self.stride = None
        self.pad = None
        self.dW = None
        self.db = None

    def forward(self, inputs, stride=1, pad=2):
        """
        Forward pass of convolution between input and filters
        inputs is in the shape of (batch_size, num of channels, height, width)
        Return the output of convolution operation in shape (batch_size, num of filters, height, width)
        use im2col here to vectorize your computations
        """
        self.X = inputs
        self.stride = stride
        self.pad = pad
        N, C, H, W = inputs.shape
        H_out = (H + 2 * pad - self.k_height) // stride + 1
        W_out = (W + 2 * pad - self.k_width) // stride + 1

        self.X_col = im2col_helper.im2col(inputs, self.k_height, self.k_width, pad, stride)
        W_col = self.W.reshape(self.num_filters, -1)
        out = W_col @ self.X_col + self.b
        out = out.reshape(self.num_filters, H_out, W_out, N).transpose(3, 0, 1, 2)
        return out

    def backward(self, dloss):
        """
        Read Transform.backward()'s docstring in this file
        dloss shape (batch_size, num of filters, output height, output width)
        Return [gradient wrt weights, gradient wrt biases, gradient wrt input to this layer]
        use im2col_bw here to vectorize your computations
        """
        N, C, H, W = self.X.shape
        dloss_col = dloss.transpose(1, 2, 3, 0).reshape(self.num_filters, -1)
        W_col = self.W.reshape(self.num_filters, -1)

        self.dW = (dloss_col @ self.X_col.T).reshape(self.W.shape)
        self.db = np.sum(dloss_col, axis=1, keepdims=True)
        dX_col = W_col.T @ dloss_col
        dX = im2col_helper.im2col_bw(
            dX_col, self.X.shape, self.k_height, self.k_width, self.pad, self.stride
        )
        return [self.dW, self.db, dX]

    def update(self, learning_rate=0.001, momentum_coeff=0.5):
        """
        Update weights and biases with gradients calculated by backward()
        Use the same momentum formula as in HW1 MLP
        """
        self.vW = momentum_coeff * self.vW - learning_rate * self.dW
        self.vb = momentum_coeff * self.vb - learning_rate * self.db
        self.W += self.vW
        self.b += self.vb

    def get_wb_conv(self):
        """
        Return weights and biases
        """
        return self.W, self.b


class MaxPool(Transform):
    """
    Implement this class - MaxPool layer
    """

    def __init__(self, filter_shape, stride):
        """
        filter_shape is (filter_height, filter_width)
        stride is a scalar
        """
        self.k_height, self.k_width = filter_shape
        self.stride = stride
        self.X_col = None
        self.max_idx = None
        self.input_shape = None

    def forward(self, inputs):
        """
        forward pass of MaxPool
        inputs: (N, C, H, W)
        """
        self.input_shape = inputs.shape
        N, C, H, W = inputs.shape
        X_reshaped = inputs.reshape(N * C, 1, H, W)
        X_col = im2col_helper.im2col(X_reshaped, self.k_height, self.k_width, padding=0, stride=self.stride)
        self.X_col = X_col
        self.max_idx = np.argmax(X_col, axis=0)
        out = X_col[self.max_idx, np.arange(self.max_idx.size)]
        H_out = (H - self.k_height) // self.stride + 1
        W_out = (W - self.k_width) // self.stride + 1
        out = out.reshape(H_out, W_out, N, C).transpose(2, 3, 0, 1)
        return out

    def backward(self, dloss):
        """
        dloss is the gradients wrt the output of forward()
        """
        N, C, H, W = self.input_shape
        dloss_flat = dloss.transpose(2, 3, 0, 1).reshape(-1)

        dX_col = np.zeros_like(self.X_col)
        dX_col[self.max_idx, np.arange(self.max_idx.size)] = dloss_flat

        dX = im2col_helper.im2col_bw(dX_col, (N * C, 1, H, W), self.k_height, self.k_width, padding=0, stride=self.stride)
        return dX.reshape(N, C, H, W)


class LinearLayer(Transform):
    """
    Implement this class - Linear layer
    """

    def __init__(self, indim, outdim, rand_seed=None):
        """
        indim, outdim: input and output dimensions
        weights shape (indim,outdim)
        Use Xavier initialization for weights, as instructed on handout
        Initialze biases as an array of zeros in shape of (outdim,1)
        """
        if rand_seed is not None:
            np.random.seed(rand_seed)
        self.W = random_weight_init(outdim, indim)
        self.b = np.zeros((outdim, 1))
        self.vW = np.zeros_like(self.W)
        self.vb = np.zeros_like(self.b)
        self.X = None
        self.dW = None
        self.db = None

    def forward(self, inputs):
        """
        Forward pass of linear layer
        inputs shape (batch_size, indim)
        """
        self.X = inputs
        return inputs @ self.W + self.b.T

    def backward(self, dloss):
        """
        Read Transform.backward()'s docstring in this file
        dloss shape (batch_size, outdim)
        Return [gradient wrt weights, gradient wrt biases, gradient wrt input to this layer]
        """
        self.dW = self.X.T @ dloss
        self.db = np.sum(dloss, axis=0, keepdims=True).T
        dX = dloss @ self.W.T
        return [self.dW, self.db, dX]

    def update(self, learning_rate=0.001, momentum_coeff=0.5):
        """
        Similar to Conv.update()
        """
        self.vW = momentum_coeff * self.vW - learning_rate * self.dW
        self.vb = momentum_coeff * self.vb - learning_rate * self.db
        self.W += self.vW
        self.b += self.vb

    def get_wb_fc(self):
        """
        Return weights and biases
        """
        return self.W, self.b


class SoftMaxCrossEntropyLoss:
    """
    Implement this class
    """

    def forward(self, logits, labels, get_predictions=False):
        """
        logits are pre-softmax scores, labels are true labels of given inputs
        labels are one-hot encoded
        logits and labels are in the shape of (batch_size, num_classes)
        returns loss as scalar
        (your loss should be the mean loss over the batch)
        """
        self.logits = logits
        self.labels = labels
        max_logits = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        self.probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        loss = -np.sum(labels * np.log(self.probs)) / logits.shape[0]
        if get_predictions:
            return loss, np.argmax(self.probs, axis=1)
        return loss

    def backward(self):
        """
        return shape (batch_size, num_classes)
        Remeber to divide by batch_size so the gradients correspond to the mean loss
        """
        batch_size = self.logits.shape[0]
        return (self.probs - self.labels) / batch_size

    def getAccu(self):
        """
        Implement as you wish, not autograded.
        """
        if self.logits is None or self.labels is None:
            return 0
        preds = np.argmax(self.logits, axis=1)
        gold = np.argmax(self.labels, axis=1)
        return np.mean(preds == gold)

class ConvNet:
    """
    Class to implement forward and backward pass of the following network -
    Conv -> LeakyRelu -> MaxPool -> Conv -> LeakyRelu -> MaxPool -> Linear -> Softmax
    For the above network run forward, backward and update
    """

    def __init__(self, rand_seed=None, leakyReluAlpha=0.1):
        """
        Initialize Conv, ReLU, MaxPool, LinearLayer, SoftMaxCrossEntropy objects
        
        Build the following architecture: 
        Conv with input shape 1x28x28, filter size of 1x3x3 and pad = 0
        then apply LeakyRelu
        then perform MaxPooling with a 2x2 filter of stride 2
        then Conv with input shape 1x13x13, filter size of 1x5x5 and pad = 0
        then apply LeakyRelu
        then perform MaxPooling with a 2x2 filter of stride 2
        then initialize linear layer with input of 16 nuerons and output of 10 neurons
        
        Specify a pad = 0 in the convolution forward calls
        
        Input: 1 x 28 x 28 images
        Output: 10 classes
    
        """
        self.conv1 = Conv((1, 28, 28), (1, 3, 3), rand_seed=rand_seed)
        self.relu1 = LeakyReLU(leakyReluAlpha)
        self.pool1 = MaxPool((2, 2), 2)
        self.conv2 = Conv((1, 13, 13), (1, 5, 5), rand_seed=rand_seed)
        self.relu2 = LeakyReLU(leakyReluAlpha)
        self.pool2 = MaxPool((2, 2), 2)
        self.flatten = Flatten()
        self.fc = LinearLayer(16, 10, rand_seed=rand_seed)
        self.loss_fn = SoftMaxCrossEntropyLoss()
        self.logits = None
        self.labels = None

    def forward(self, inputs, y_labels):
        """
        Implement forward function and return loss and predicted labels
        Arguments -
        1. inputs => input images of shape batch x channels x height x width
        2. labels => true labels of shape (batch_size, num_classes)
        Return loss and predicted labels after one forward pass
        """
        out = self.conv1.forward(inputs, stride=1, pad=0)
        out = self.relu1.forward(out)
        out = self.pool1.forward(out)
        out = self.conv2.forward(out, stride=1, pad=0)
        out = self.relu2.forward(out)
        out = self.pool2.forward(out)
        out = self.flatten.forward(out)
        self.logits = self.fc.forward(out)
        self.labels = y_labels
        loss = self.loss_fn.forward(self.logits, y_labels)
        preds = np.argmax(self.logits, axis=1)
        return loss, preds

    def backward(self):
        """
        Implement this function to compute the backward pass
        Hint: Make sure you access the right values returned from the forward function
        DO NOT return anything from this function
        """
        grad = self.loss_fn.backward()
        grad = self.fc.backward(grad)[2]
        grad = self.flatten.backward(grad)
        grad = self.pool2.backward(grad)
        grad = self.relu2.backward(grad)
        grad = self.conv2.backward(grad)[2]
        grad = self.pool1.backward(grad)
        grad = self.relu1.backward(grad)
        self.conv1.backward(grad)

    def update(self, learning_rate, momentum_coeff):
        """
        Implement this function to update weights and biases with the computed gradients
        Arguments -
        1. learning_rate
        2. momentum_coefficient
        """
        self.conv1.update(learning_rate, momentum_coeff)
        self.conv2.update(learning_rate, momentum_coeff)
        self.fc.update(learning_rate, momentum_coeff)

def labels2onehot(labels):
    return np.eye(np.max(labels) + 1)[labels].astype(np.float32)


if __name__ == "__main__":
    """
    You can implement your training and testing loop here.
    You MUST use your class implementations to train the model and to get the results.
    DO NOT use pytorch or tensorflow get the results. The results generated using these
    libraries will be different as compared to your implementation.
    """
    with np.load("../fashion_mnist.npz") as data:
        trainX = data["trainX"]
        testX = data["testX"]
        trainY = data["trainY"]
        testY = data["testY"]

    trainX = trainX.reshape(-1, 1, 28, 28)
    testX = testX.reshape(-1, 1, 28, 28)

    num_classes = 10
    batch_size = 32
    epochs = 50
    learning_rate = 0.001
    momentum = 0.9

    model = ConvNet(leakyReluAlpha=0.05)

    train_loss = []
    test_loss = []
    train_acc = []
    test_acc = []

    n_train = trainX.shape[0]
    n_test = testX.shape[0]

    for _ in range(epochs):
        perm = np.random.permutation(n_train)
        for start in range(0, n_train, batch_size):
            end = min(start + batch_size, n_train)
            idx = perm[start:end]
            xb = trainX[idx]
            yb = np.zeros((idx.shape[0], num_classes), dtype=np.float32)
            yb[np.arange(idx.shape[0]), trainY[idx]] = 1.0
            model.forward(xb, yb)
            model.backward()
            model.update(learning_rate, momentum)

        total_loss = 0.0
        total_correct = 0
        for start in range(0, n_train, batch_size):
            end = min(start + batch_size, n_train)
            xb = trainX[start:end]
            batch_y = trainY[start:end]
            yb = np.zeros((batch_y.shape[0], num_classes), dtype=np.float32)
            yb[np.arange(batch_y.shape[0]), batch_y] = 1.0
            loss, preds = model.forward(xb, yb)
            total_loss += loss * (end - start)
            total_correct += np.sum(preds == trainY[start:end])
        train_loss.append(total_loss / n_train)
        train_acc.append(total_correct / n_train)

        total_loss = 0.0
        total_correct = 0
        for start in range(0, n_test, batch_size):
            end = min(start + batch_size, n_test)
            xb = testX[start:end]
            batch_y = testY[start:end]
            yb = np.zeros((batch_y.shape[0], num_classes), dtype=np.float32)
            yb[np.arange(batch_y.shape[0]), batch_y] = 1.0
            loss, preds = model.forward(xb, yb)
            total_loss += loss * (end - start)
            total_correct += np.sum(preds == testY[start:end])
        test_loss.append(total_loss / n_test)
        test_acc.append(total_correct / n_test)

    os.makedirs("./plots", exist_ok=True)
    plt.figure()
    plt.plot(train_loss, label="train loss")
    plt.plot(test_loss, label="test loss")
    plt.plot(train_acc, label="train accuracy")
    plt.plot(test_acc, label="test accuracy")
    plt.xlabel("epoch")
    plt.ylabel("value")
    plt.legend()
    plt.tight_layout()
    plt.savefig("./plots/cnn_curves.png")
    plt.close()

    print(f"final test accuracy: {test_acc[-1]:.4f}")
