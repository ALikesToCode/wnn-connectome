import numpy as np


class PredictionModel:
    def __init__(self):
        self.out = np.zeros(2, dtype=np.float32)

    def predict(self, data_point):
        if not data_point.need_prediction:
            return None
        return self.out
