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
# RATES=0.8,0.5,...: the current model also said at these slower engine rates (results/synth/male_lip_rate<r>,
# its articulators gyrofit/artic_rate<r>), each measured word taking the rate nearest its length (compare.py's
# Rates), timed by results/compare_lip_rates. prep_artic.py and fit_tilt12.py then read and write *_rates files.
RATES = [r for r in os.environ.get("RATES", "").split(",") if r]
TAG = "_rates" if RATES else ""
SYNTHS = ["male_lip"] + [f"male_lip_rate{r}" for r in RATES]
TRIALS = f"{RESULTS}/compare_lip{TAG}/trials.csv"
ARTICS = {1.0: ARTIC, **{float(r): f"{ARTIC}_rate{r}" for r in RATES}}   # engine rate -> its articulators
os.makedirs(CACHE, exist_ok=True)
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)
