"""Where gyrofit reads and writes. The recordings and results/ sit next to the repo by default
(../data/hybrid_accel_5ch_emg_6ch, ../results); ACCEL_DATA and ACCEL_RESULTS override them.
Caches and outputs go to <results>/gyrofit. Importing this also puts accel/tools on the path,
for compare.py."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
DATA = os.environ.get("ACCEL_DATA", os.path.join(ROOT, "data", "hybrid_accel_5ch_emg_6ch")).replace("\\", "/")
RESULTS = os.environ.get("ACCEL_RESULTS", os.path.join(ROOT, "results")).replace("\\", "/")
CACHE = f"{RESULTS}/gyrofit"
ARTIC = f"{CACHE}/artic"
os.makedirs(CACHE, exist_ok=True)
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)
