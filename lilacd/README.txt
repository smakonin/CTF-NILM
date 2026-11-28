LILACD supplementary named-event test

This test trains on isolated-load recordings and evaluates relay-name and
direction matches within 0.5 seconds on 13 two-load recordings. The event
ledger includes all misses and false calls. The manuscript uses this frozen
test with the 0.50 classifier threshold. The archive does not include raw
waveforms. Obtain LILAC.tar.xz from https://www.cs.cit.tum.de/dis/resources/lilacd/.

Use the CTF-NILM v1.0.0 numerical environment, including Python 3.12, NumPy
1.26.4, pandas 2.3.0, SciPy 1.16.0 and scikit-learn 1.7.2. Install XZ Utils.
Put the file at LILACD/LILAC.tar.xz under CTF_DATASETS, which defaults to
~/ai/datasets. From this directory run:

  python lilacd_transfer_extract.py single 900 80
  python lilacd_transfer_extract.py double 100 48
  python lilacd_transfer_score.py
  python summarize_events.py

Use an empty lilacd_transfer directory for a fresh extraction after saving the
supplied manifest.csv and events.csv as references. Compare the regenerated
files to the supplied reference CSVs. The scoring uses 100 ms active power
blocks. The last command generates the event table rows and vector TikZ
timeline directly from the ledger.

In a Git checkout, verify the frozen manifest and event ledger after scoring:

  git diff --exit-code -- lilacd_transfer/manifest.csv lilacd_transfer/events.csv

See verification.md for the reference hashes and event counts.
