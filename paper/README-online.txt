Online Resource 1
When Does Load Tracking Improve Daily Energy Estimates? Evidence from Eight Residential, Campus and Industrial NILM Datasets
Stephen Makonin, Simon Fraser University, smakonin@sfu.ca

This archive contains derived analysis outputs, the original protocol table and scripts for the three numerical tables and three vector figures. Source measurements are available separately from the providers in dataset-rights.md. In a directory containing the extracted files, run the following, in order, using Python 3:

python3 site-sensitivity.py
python3 build-tables.py
python3 render-figures.py

Tested with Python 3.12.14, NumPy 2.5.4, pandas 3.1.0, Matplotlib 3.11.2 and Times New Roman. The table scripts produce LaTeX row fragments. The figure script produces energy-figure.tex and two PDF figures. The calculations begin with archived analysis outputs. Raw-data ingestion, commissioning and tracker inference are outside the scope of these scripts.
