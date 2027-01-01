# Caco-2

Source: [TDC_Caco2_Wang_4259569](https://tdcommons.ai/single_pred_tasks/adme/#caco-2-cell-effective-permeability-wang-et-al).
[Original file](https://dataverse.harvard.edu/api/access/datafile/4259569?format=original), accessed 2026-10-24.
Target: Caco-2 log10(Papp / cm s⁻¹); copied without an additional transform.
Wang et al., *Journal of Chemical Information and Modeling* 56 (2016), 763–773,
“ADME Properties Evaluation in Drug Discovery: Prediction of Caco-2 Cell Permeability
Using a Combination of NSGA-II and Boosting.” The original file has 910 rows. The TDC overview lists 906. The notebook removes duplicate structures before splitting.

The notebook reads [upstream.csv](upstream.csv) in this directory. It keeps the original source file intact and writes processed tables under `output/`. The validation set is one fifth of a seeded random split.

[PyTDC](https://pytdc.arcell.ai/datasets/adme/Caco2_Wang) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for this dataset. The random split is for the SPIRE example. The TDC scaffold benchmark uses a different protocol.
