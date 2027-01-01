# Lipophilicity

Source: [TDC_Lipophilicity_AstraZeneca_4259595](https://tdcommons.ai/single_pred_tasks/adme/#lipophilicity-astrazeneca).
[Original file](https://dataverse.harvard.edu/api/access/datafile/4259595?format=original), accessed 2026-10-24.
Target: logD at pH 7.4; copied without an additional transform.

The notebook reads [upstream.csv](upstream.csv) in this directory. It keeps the original source file intact and writes processed tables under `output/`. The validation set is one fifth of a seeded random split.

[PyTDC](https://pytdc.arcell.ai/datasets/adme/Lipophilicity_AstraZeneca) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for this dataset. The random split is for the SPIRE example. The TDC scaffold benchmark uses a different protocol.
