import sys
import os

_inner = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "Explainaible-Ai-based-Diabetic-Retniopathy-Prediction-using-symptoms-main"))
if _inner not in sys.path:
    sys.path.insert(0, _inner)

from cnn1d_model import CNN1D_DR_Model
