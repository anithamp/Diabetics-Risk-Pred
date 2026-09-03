import sys
import os

# Ensure the directory with the model files is in sys.path
_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _dir not in sys.path:
    sys.path.insert(0, _dir)

from ann_model import ANN_DR_Model
