import numpy as np
from scipy.stats import loguniform, randint, uniform

import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA

seed = 1234

class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden_dim=64, n_layers=2, dropout=0.2, lr=1e-3, weight_decay=1e-4,
                 epochs=100, batch_size=32, pos_weight=1.0, device="cpu", random_state=seed):
        # sklearn requires every argument to be stored under the same name, with no changes
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.pos_weight = pos_weight
        self.device = device
        self.random_state = random_state

    def _build(self, n_features):
        layers, d = [], n_features
        for _ in range(self.n_layers):
            layers += [nn.Linear(d, self.hidden_dim), nn.ReLU(), nn.Dropout(self.dropout)]
            d = self.hidden_dim
        layers.append(nn.Linear(d, 1))            # one output: the logit for "arrhythmia"
        return nn.Sequential(*layers)

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        y_np = np.array(y)                                    # np.array copies; np.asarray may not
        self.classes_ = np.unique(y_np)
        X = torch.as_tensor(np.array(X, dtype=np.float32), device=self.device)
        y = torch.as_tensor(np.array(y_np, dtype=np.float32), device=self.device).unsqueeze(1)

        self.model_ = self._build(X.shape[1]).to(self.device)   # input size is read from the data
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr,
                                weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([self.pos_weight], device=self.device))
        gen = torch.Generator().manual_seed(self.random_state)

        self.model_.train()
        for _ in range(self.epochs):
            perm = torch.randperm(X.shape[0], generator=gen)
            for i in range(0, X.shape[0], self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.model_(X[idx]), y[idx])
                loss.backward()
                opt.step()
        return self

    def predict_proba(self, X):
        self.model_.eval()
        with torch.no_grad():
            X = torch.as_tensor(np.array(X, dtype=np.float32), device=self.device)
            p1 = torch.sigmoid(self.model_(X)).squeeze(1).cpu().numpy()
        return np.column_stack([1 - p1, p1])        # columns: P(normal), P(arrhythmia)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
