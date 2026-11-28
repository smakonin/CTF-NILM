# CTF-NILM

Continuous-time factorial non-intrusive load monitoring estimates named loads from an aggregate electricity meter. This repository accompanies *When Does Load Tracking Improve Daily Energy Estimates? Evidence from Eight Residential, Campus and Industrial NILM Datasets* by Stephen Makonin. It supplies raw-measurement tracker replays and manuscript-level analysis for all eight datasets.

## Reproduction scope

| Dataset | Raw-measurement replay in this checkout | Validation scope |
|---|---|---|
| IMDELD | Included | 8 machines × 36 evaluation dates, 288 daily rows |
| HIPE | Included | 10 machines × 85 evaluation dates, 850 daily rows |
| COMBED | Included | 5 Academic Block loads × 21 evaluation dates, 105 daily rows |
| AMPds2 | Included | 18 loads × 723 evaluation dates, 13,014 daily rows |
| R1Hz | Included | 18 circuits × 754 evaluation dates, 13,572 daily rows |
| ENERTALK | Included | First frozen 16 evaluation homes, 56 meter channels × 14 dates, 784 rows including unavailable outputs |
| RAE | Included | 2 homes, 35 circuit groups, 2,364 daily rows |
| REFIT | Included | 20 homes, 180 recorded slots, 96,489 daily rows; the paper excludes three unused slots before scoring its 177 loads |

For each included replay, all daily keys and numerical columns were checked against the archived scores. Use the pinned raw-replay environment. In a second environment (NumPy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1), the number of loads passing the target was unchanged on IMDELD, HIPE and R1Hz, but some daily values differed. Use a separate environment for figure production.

The raw replays fit named load models on commissioning readings and predict from feeder measurements on the subsequent evaluation dates. The industrial benchmark uses commissioning means by local weekday and hour; the R1Hz benchmark uses a commissioning mean. The pass criterion is at most 20% normalized absolute daily energy error on matched observed time. The saved reference files in `results/` are the comparison targets. The IMDELD and HIPE raw replays cover the primary machine scores. The separate fan-event, Hart85 and timing-tolerance analyses are supplied as derived results for the paper figures and tables.

## Raw-data replays

Use Python 3.12 and install the numerical packages in `requirements.txt` in a dedicated environment. Set `CTF_DATASETS` to the parent directory of the downloaded datasets. It defaults to `~/ai/datasets`. Obtain the measurements under the terms in [the release register](paper/dataset-rights.md). Run these commands from the root of a clean checkout:

| Dataset | Required files below the data directory | Commands in order |
|---|---|---|
| IMDELD | `IMDELD/mvlv-transformer.csv`, `IMDELD/Appliances.zip` | `python imdeld/factory_test.py`, `python industrial-paired/imdiagnose.py`, `python verify.py IMDELD` |
| HIPE | `HIPE/hipe-full.zip` (three-month release) | `python industrial-paired/prepare.py`, `python industrial-paired/hipe.py`, `python verify.py HIPE` |
| R1Hz | `R1Hz/appliances.csv`, `R1Hz/power.csv`, `R1Hz/reactive.csv` (expanded CSVs with markers) | `python r1hz-full/replay.py`, `python verify.py R1Hz` |
| COMBED | Extracted CSVs under `COMBED/iiitd/Academic Block/` | `python industrial-paired/combed.py`, `python verify.py COMBED` |
| AMPds2 | `AMPds.v2/Electricity_P.csv`, `AMPds.v2/Electricity_Q.csv` | `python industrial-paired/ampds2.py`, `python verify.py AMPds2` |
| ENERTALK | Original ZIPs in `ENERTALK/archives/enertalk-dataset-HH.zip` for the 16 homes in [periods.json](enertalk/periods.json) | `python enertalk/replay.py enertalk-output`, `python verify.py ENERTALK` |
| RAE | Original `RAE/house{1,2}_power_blk*.csv` and corresponding `house{1,2}_subs_blk*.csv` | `bash industrial-paired/rae_prepare.sh`, `python industrial-paired/rae_refit.py RAE`, `python verify.py RAE` |
| REFIT | Cleaned release extracted as `REFIT_cleaned/House_*.csv` | `python industrial-paired/rae_refit.py REFIT`, `python verify.py REFIT` |

ENERTALK reads native timestamped active and reactive power from the ZIP/Parquet archives. Each frozen three-day commissioning period is followed by fourteen evaluation days. Use a new output directory for each replay. The verifier compares status, missing benchmark values and availability as well as energy. A channel with no matched commissioning evidence retains its evaluation rows and zero prediction. RAE preparation uses Bash, ripgrep (`rg`) and awk to derive the minute-aligned active and reactive feeder readings. REFIT uses the first observation within the first twelve seconds of a minute. Both report daily energy on matched observed time.

After running both industrial datasets, `python industrial-paired/report.py` generates the plant summaries. HIPE preparation caches arrays beside its script. Use a fresh checkout when changing the source archive. The verification command checks every daily load/date key and numerical column against the archived reference (absolute and relative tolerance of 0.000001). A successful script exit during estimation alone does not establish numerical agreement.

## LILACD laboratory event test

The supplementary LILACD test fits the edge classifiers on isolated-load recordings and checks appliance names and transition times in 13 two-load recordings. The eight field datasets supply all daily kWh results. The frozen LILACD test matched 9 of 26 starts and 2 of 26 shutoffs. It produced one false start and zero false shutoffs.

The [LILACD instructions](lilacd/README.txt) cover archive extraction, event scoring, and regeneration of the event table and vector timeline. Version 1.1.0 replays both frozen recording blocks directly from the source archive. All 128 extracted inputs matched the archived power series and relay labels. The [verification record](lilacd/verification.md) lists the archive size, environment and hashes for the reproduced manifest and event ledger.

## Rebuilding the paper outputs

Use the plotting dependencies in `paper/requirements.txt` and install Times New Roman for the manuscript typography. From `paper/`, run `python site-sensitivity.py`, `python build-tables.py`, and `python render-figures.py`. These scripts read the supplied derived results and produce three numerical table fragments, a paired-load TikZ figure, and two vector fan figures. The protocol table is authored LaTeX. The input release register gives the citations for all eight datasets.

## License

Copyright 2026 Stephen Makonin. The project software is licensed under the GNU General Public License, version 3 only (SPDX: GPL-3.0-only). See [LICENSE](LICENSE). The measurement datasets remain subject to their respective providers’ terms.
