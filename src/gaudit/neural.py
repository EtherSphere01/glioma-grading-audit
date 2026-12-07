"""Neural tabular baselines — Kaggle GPU only (PyTorch is deliberately NOT installed locally).

FT-Transformer: Gorishniy et al., NeurIPS 2021 ('Revisiting Deep Learning Models for Tabular Data'), via the authors' package
`rtdl_revisiting_models`. NAIM: Caruso et al. 2026, AI Open, doi:10.1016/j.aiopen.2026.02.005 — the official code is GitHub-only;
it will be vendored (with licence) only after the user authorises downloading third-party code. Until then NAIMClassifier raises."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class FTTransformerClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, seed: int = 0, epochs: int = 200, patience: int = 20, lr: float = 1e-4, weight_decay: float = 1e-5, batch_size: int = 64):
        self.seed, self.epochs, self.patience, self.lr, self.weight_decay, self.batch_size = seed, epochs, patience, lr, weight_decay, batch_size

    def fit(self, X, y):
        import torch
        from rtdl_revisiting_models import FTTransformer
        from sklearn.model_selection import train_test_split
        torch.manual_seed(self.seed)
        X = np.asarray(X, np.float32); y = np.asarray(y, np.int64)
        self.classes_ = np.array([0, 1])
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dev_ = dev
        self.model_ = FTTransformer(n_cont_features=X.shape[1], cat_cardinalities=[], d_out=2, **FTTransformer.get_default_kwargs()).to(dev)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.15, stratify=y, random_state=self.seed)  # inner early-stopping split (training data only)
        tX, tY = torch.tensor(Xtr, device=dev), torch.tensor(ytr, device=dev)
        vX, vY = torch.tensor(Xva, device=dev), torch.tensor(yva, device=dev)
        best, bad, state = np.inf, 0, None
        for _ in range(self.epochs):
            self.model_.train()
            perm = torch.randperm(len(tX), device=dev)
            for i in range(0, len(tX), self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = torch.nn.functional.cross_entropy(self.model_(tX[b], None), tY[b])
                loss.backward(); opt.step()
            self.model_.eval()
            with torch.no_grad():
                vl = float(torch.nn.functional.cross_entropy(self.model_(vX, None), vY))
            if vl < best - 1e-4:
                best, bad, state = vl, 0, {k: v.detach().clone() for k, v in self.model_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if state is not None:
            self.model_.load_state_dict(state)
        return self

    def predict_proba(self, X):
        import torch
        self.model_.eval()
        with torch.no_grad():
            p = torch.softmax(self.model_(torch.tensor(np.asarray(X, np.float32), device=self.dev_), None), 1).cpu().numpy()
        return p

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class NAIMClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, X, y):
        raise RuntimeError("NAIM requires the authors' code (github.com/cosbidev/NAIM) to be vendored with its licence. "
                           "Pending user authorisation to download third-party code; the model is skipped and reported as not run.")
