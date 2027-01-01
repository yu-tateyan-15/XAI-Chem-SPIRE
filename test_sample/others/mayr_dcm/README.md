# Mayr nucleophilicity in DCM

Source: [BNNLab_Mayr_GAS_SET_DCM](https://github.com/BNNLab/Nucleophilicity).
[Original file](https://raw.githubusercontent.com/BNNLab/Nucleophilicity/main/GAS_SET_16_Descriptors.csv), accessed 2026-10-24.
Target: Mayr N (DCM); copied without an additional transform.
The 904-row source has 372 DCM observations. The original training filter retains
B/Si and excludes 19 Sn/Ge-containing structures, leaving 353 molecules.
The three reconstruction examples use endpoints with complete OpenFF Sage assignments.
Data accompany “Predicting Solvent-Dependent Nucleophilicity Parameter with a Causal
Structure Property Relationship”; [archived release](https://doi.org/10.5281/zenodo.4705840).

The notebook reads [upstream.csv](upstream.csv) in this directory. It keeps the original source file intact and writes processed tables under `output/`. The validation set is one fifth of a seeded random split.

The endpoint is the measured Mayr N in dichloromethane. The graph predictor does not use the published quantum descriptors. See the [original data release](https://zenodo.org/records/4705840) for attribution and terms.
