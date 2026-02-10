"""
Spring 2026, 10-707
Assignment-1

MLP Implementation

IMPORTANT:
    DO NOT change any function signatures
"""

import numpy as np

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
        #TODO
        pass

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
        # TODO
        pass

    def backward(self, grad_wrt_out):
        """
        :param grad_wrt_out:
            (outdim, batch_size) gradient matrix from previous Transform
        
        Hint: you may find np.where useful for this
        """
        # TODO 
        pass
                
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
        # TODO
        pass
    
    def forward(self, x):
        """
        :param x: (indim, batch_size) input matrix
        :return: (outdim, batch_size) output matrix
        """
        # TODO
        pass

    def backward(self, grad_wrt_out):
        """
        :param grad_wrt_out:
            (outdim, batch_size) gradient matrix from next Transform
        :return grad_wrt_x:
            (indim, batch_size) gradient matrix for previous Transform

        NOTE:
        Your backward call should accumulate gradients.
        """
        # TODO
        pass

    def step(self):
        """
        Apply gradients calculated by backward() to update the parameters
        
        NOTE:
        Make sure your gradient step takes into account momentum.
        Use alpha as the momentum parameter.
        """
        # TODO
        pass

    def zerograd(self):
        # TODO
        pass

    def getW(self):
        """
        :return: (outdim, indim), i.e. W shape
        """
        # TODO
        pass

    def getb(self):
        """
        :return: (outdim, 1), i.e. b shape
        """
        # TODO
        pass

    def loadparams(self, w, b):
        """
        Load parameters of linear layer (for autograder)

        :param w: weight matrix
        :param b: bias matrix
        """
        # TODO
        pass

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
        # TODO
        pass
        
    def backward(self):
        """
        :return: (num_classes, batch_size) gradient matrix

        NOTE:
        Don't forget to divide by batch_size because your loss is a mean
        """
        # TODO
        pass

    def getAccu(self):
        """
        Return accuracy here (as you wish).
        This part is not autograded.
        """
        # TODO
        pass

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
        # TODO
        pass

    def forward(self, x, train=True):
        """
        :param x: (indim, batch_size) input matrix
        :param train: optional param indicating training
        """
        # TODO
        pass

    def backward(self, grad_wrt_out):
        """
        :param grad_wrt_out:
            (outdim, batch_size) gradient matrix from next Transform
        :return grad_wrt_x:
            (indim, batch_size) gradient matrix for previous Transform
        """
        # TODO
        pass

    def step(self):
        # TODO
        pass

    def zerograd(self):
        # TODO
        pass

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
        # TODO
        pass

    def getWs(self):
        """
        Return the weights for each layer, according to description in loadparams()
        e.g., Ws may be [LinearMap1.W, LinearMap2.W]
        """
        # TODO
        pass

    def getbs(self):
        """
        Return the biases for each layer, according to description in loadparams()
        e.g., bs may be [LinearMap1.b, LinearMap2.b]
        """
        # TODO
        pass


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
        # TODO
        pass

    def forward(self, x, train=True):
        """
        :param x: (indim, batch_size) input matrix
        :param train: optional param indicating training
        """
        # TODO
        pass

    def backward(self, grad_wrt_out):
        """
        :param grad_wrt_out:
            (outdim, batch_size) gradient matrix from next Transform
        :return grad_wrt_x:
            (indim, batch_size) gradient matrix for previous Transform
        """
        # TODO
        pass

    def step(self):
        # TODO
        pass

    def zerograd(self):
        # TODO
        pass

    def loadparams(self, Ws, bs):
        """
        Load parameters for autograder (follow similar steps to SingleLayerMLP)
        e.g. [LinearMap1.W, LinearMap2.W, ...]
        """
        # TODO
        pass

    def getWs(self):
        # TODO
        pass

    def getbs(self):
        # TODO
        pass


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
    # TODO
    pass