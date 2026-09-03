import sys
import os

_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _dir not in sys.path:
    sys.path.insert(0, _dir)

from lstm_model import LSTM_DR_Model
