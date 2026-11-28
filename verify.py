"""Compare a completed daily replay with the published reference outputs."""
import argparse
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("dataset", choices=["IMDELD", "HIPE", "R1Hz", "COMBED", "AMPds2", "RAE", "REFIT", "ENERTALK"])
dataset = parser.parse_args().dataset
files = {"ENERTALK": ("enertalk-output/heldout_daily.csv","enertalk_daily.csv.gz"),
         "RAE": ("industrial-paired/rae_refit_daily/RAE_*.csv","rae_daily.csv.gz"),
         "REFIT": ("industrial-paired/rae_refit_daily/REFIT_*.csv","refit_daily.csv.gz"),
         "COMBED": ("industrial-paired/combed_academic_daily.csv", "combed_daily.csv.gz"),
         "AMPds2": ("industrial-paired/ampds2_mhe_daily.csv", "ampds2_daily.csv.gz"),
         "IMDELD": ("industrial-paired/imdeld_diagnostic.csv", "imdeld_diagnostic.csv"),
         "HIPE": ("industrial-paired/hipe_daily.csv", "hipe_daily.csv"),
         "R1Hz": ("r1hz-full/daily.csv", "r1hz_daily.csv.gz")}
actual, expected = files[dataset]
keys = ["date", {"R1Hz": "meter", "AMPds2": "load", "COMBED": "load"}.get(dataset, "machine")]
if dataset in ("RAE","REFIT"):
    keys = ["home","date","load"]
elif dataset == "ENERTALK":
    keys = ["home","date","meter"]
def read(path):
    paths = sorted(path.parent.glob(path.name))
    if not paths:
        raise FileNotFoundError(path)
    table = pd.concat([pd.read_csv(f) for f in paths]).set_index(keys, verify_integrity=True)
    return table.sort_index().sort_index(axis=1)
pd.testing.assert_frame_equal(read(root/actual), read(root/"results"/expected),
                              check_dtype=False, rtol=1e-6, atol=1e-6)
print(f"{dataset}: all daily keys, status fields and numerical results match the reference within tolerance.")
