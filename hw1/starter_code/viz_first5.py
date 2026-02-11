import numpy as np
import matplotlib.pyplot as plt


with np.load("fashion_mnist.npz") as data:
    trainX = data["trainX"]
    testX = data["testX"]
    trainY = data["trainY"]
    testY = data["testY"]

fig, axes = plt.subplots(1, 5, figsize=(10, 2))
for idx, ax in enumerate(axes):
    img = trainX[idx].reshape(28, 28)
    ax.imshow(img, cmap="gray")
    ax.set_title(f"label: {trainY[idx]}")
    ax.axis("off")

plt.tight_layout()
plt.show()
