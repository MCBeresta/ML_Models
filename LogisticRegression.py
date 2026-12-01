eps = 1e-15
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from functions import generate_batches
from functions import logit
from functions import sigmoid
import pandas as pd
import scipy.linalg as sla
import matplotlib.pyplot as plt

class MyLogisticRegression(BaseEstimator, ClassifierMixin):
    def __init__(self):
        self.w = None

    def fit(self, X, y, epochs=10, lr=0.0001, batch_size=100):
        l, n = X.shape
        if self.w is None:
            np.random.seed(42)
            self.w = np.random.randn(n + 1)

        X_train = np.concatenate((np.ones((l, 1)), X), axis=1)

        losses = []


        for i in range(epochs):
            for X_batch, y_batch in generate_batches(X_train, y, batch_size):


                predictions = sigmoid(X_batch @ self.w)
                predictions = np.clip(predictions, eps, 1 - eps)
                loss = -1 * (np.sum((y_batch * np.log(predictions) + (1- y_batch) * np.log(1 - predictions))))

                assert (np.array(loss).shape == tuple())

                losses.append(loss)

                self.w -= lr * self.get_grad(X_batch, y_batch, predictions)
        self.is_fitted_ = True

        return self


    def get_grad(self, X_batch, y_batch, predictions):


        grad_basic = X_batch.T @ (predictions - y_batch)
        assert grad_basic.shape == (X_batch.shape[1],)

        return grad_basic

    def predict_proba(self, X):
        l, n = X.shape
        X_ = np.concatenate((np.ones((l, 1)), X), axis=1)
        return sigmoid(logit(X_, self.w))

    def _predict_proba_internal(self, X):

        return sigmoid(logit(X, self.w))

    def predict(self, X, threshold=0.5):
        check_is_fitted(self, ['w'])
        return (self.predict_proba(X) >= threshold)

    def get_weights(self):
        return self.w.copy()


    def __loss(self, y, p):
        p = np.clip(p, 1e-10, 1 - 1e-10)
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))