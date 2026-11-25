from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class ChurnModel(Protocol):
    name: str

    def fit(self, X, y, users=None) -> "ChurnModel": ...

    def predict_proba(self, X, users=None) -> np.ndarray: ...
