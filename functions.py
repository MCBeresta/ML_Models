import numpy as np
def logit(x, w):
    return np.dot(x, w)

def sigmoid(h):
    return 1. / (1 + np.exp(-h))
def generate_batches(X, y, batch_size):
    """
    X: np.array признаков
    y: np.array ответов
    batch_size: размер одного батча
    """
    assert len(X) == len(y)
    np.random.seed(42)

    X = np.array(X)
    y = np.array(y)


    perm = np.random.permutation(len(X))
    count = len(X) // batch_size
    for i in range(count):
        batch_idx = perm[(i)*batch_size:(i + 1 ) * batch_size]
        yield  (X[batch_idx], y[batch_idx])