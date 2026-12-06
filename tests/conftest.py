import os
import sys

# Modules live in surrogate/ (paper code and its shared modules)
# and read data via paths relative to the repo root (xflr5_baselines/, anchor points/), so run from there.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "surrogate")]
os.chdir(ROOT)
