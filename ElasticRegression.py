import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from functions import generate_batches
from functions import logit
from functions import sigmoid
import pandas as pd
import scipy.linalg as sla
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.linear_model import LinearRegression, Lasso, Ridge

from LogisticRegression import MyLogisticRegression


class MyElasticLogisticRegression(MyLogisticRegression):
    def __init__(self, l1_coef=0.1, l2_coef=0.1):
        self.l1_coef = l1_coef
        self.l2_coef = l2_coef
        self.w = None

    def __loss(self, y, predictions):
        return (-1 * (
            np.sum((y_batch * np.log(predictions) + (1 - y_batch) * np.log(1 - predictions)))) + self.l1_coef * np.sum(
            np.abs(self.w[1:])) + self.l2_coef * np.sum((self.w[1]) ** 2))

    def get_grad(self, X_batch, y_batch, predictions):
        grad_basic = X_batch.T @ (predictions - y_batch)

        grad_l1 = self.l1_coef * np.sign(self.w)
        grad_l2 = self.l2_coef * 2 * self.w
        grad_l1[0] = 0
        grad_l2[0] = 0

        assert grad_l1[0] == grad_l2[0] == 0
        assert grad_basic.shape == grad_l1.shape == grad_l2.shape == (X_batch.shape[1],)

        return grad_basic + grad_l1 + grad_l2