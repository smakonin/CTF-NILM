# LILACD raw replay verification

The clean-checkout test ran against the source provider's LILAC.tar.xz
(37,407,803,712 bytes). The test extracted the frozen 80 single-load and 48
two-load recordings using stream offsets 900 and 100 respectively, following
the commands in README.txt. Each extracted input contained the same recording
name, 100 ms active power array and relay label sequence as the archived input.

Scoring selected 72 single-load commissioning recordings and 13 two-load
evaluation recordings. The regenerated manifest and event ledger matched the
frozen references byte for byte.

| Event | Scheduled | Correct | Missed | False calls |
|---|---:|---:|---:|---:|
| Start | 26 | 9 | 17 | 1 |
| Shutoff | 26 | 2 | 24 | 0 |

The raw replay used Python 3.12.14, NumPy 1.26.4, pandas 2.3.0, SciPy 1.16.0,
scikit-learn 1.7.2 and XZ Utils 5.8.4. Each numerical thread pool was limited
to one thread. The laboratory event test uses the two specified archive
blocks. The eight field datasets supply daily energy scores.

| Reproduced file | SHA-256 |
|---|---|
| lilacd_transfer/manifest.csv | 27d518f85abd6ed1a5bb90b8a19f734906ae80ebd2ae6a78356bfe63219e31cb |
| lilacd_transfer/events.csv | 5405edab6ffa7490efcc6daf3a0df13195b9eed7eeb3f6cd3b5752d9486e16bb |
