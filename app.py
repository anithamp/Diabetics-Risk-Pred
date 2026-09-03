import os
import sys

# Add both current directory and inner project directory to sys.path
_current_dir = os.path.dirname(os.path.abspath(__file__))
_inner_dir = os.path.join(_current_dir, "Explainaible-Ai-based-Diabetic-Retniopathy-Prediction-using-symptoms-main")

for p in [_inner_dir, _current_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Execute the main application
_inner_app = os.path.join(_inner_dir, "app.py")
with open(_inner_app, "rb") as _f:
    _code = compile(_f.read(), _inner_app, "exec")
    exec(_code, globals())
