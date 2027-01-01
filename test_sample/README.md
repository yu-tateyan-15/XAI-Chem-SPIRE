# Molecular property examples

Run notebooks from the repository root. Each dataset directory contains its input files. The two notebooks whose names begin with `00` contain the executed data and pairing steps. Notebooks 01–04 specify the analysis to run. They do not report results from a completed 20 + 20 trial study. Intermediate tables, checkpoints and figures stay under each dataset's `output/` directory.

## Eight benchmark tasks

| Task | Development molecules | Validation per fold | Supplier test | Source and reference |
|---|---:|---:|---:|---|
| [Calculated log P](crippen/) | 4,198 | 838–841 | — | [WISP](https://github.com/kerjans/ml-XAI/tree/a124bc2b1740a29db1127e389ece1f4ee1adacd8/datasets), [Wildman and Crippen](https://doi.org/10.1021/ci990307l). The reference includes attached hydrogens. |
| [N minus O](N_minus_O/) | 6,891 | 1,377–1,379 | 2,967 | [iBenchmark](https://doi.org/10.1186/s13321-021-00519-x). Each nitrogen contributes +1 and each oxygen −1. |
| [Amide](amide_class/) | 6,988 | 1,397–1,398 | 2,997 | [iBenchmark](https://github.com/ci-lab-cz/ibenchmark). The supplied labels identify the annotated atoms. |
| [Pharmacophore](pharmacophore/) | 6,988 | 1,397–1,398 | 2,996 | [iBenchmark](https://github.com/ci-lab-cz/ibenchmark). Use the published pattern and atom mask. |
| [3MR](3mr/) | 2,301 | 460–461 | 576 | [MolRep](https://doi.org/10.1016/j.patter.2022.100628). The mask identifies the specified three-membered ring motifs. |
| [Ames mutagenicity](ames/) | 6,130 | 1,226 | — | [WISP](https://github.com/kerjans/ml-XAI/tree/a124bc2b1740a29db1127e389ece1f4ee1adacd8/datasets). Use the five supplied folds for this version of [Ames](https://doi.org/10.1021/ci900161g). |
| [ESOL](esol/) | 1,110 | 220–225 | — | [WISP](https://github.com/kerjans/ml-XAI/tree/a124bc2b1740a29db1127e389ece1f4ee1adacd8/examples), [Delaney](https://doi.org/10.1021/ci034243x). Measured aqueous log S. |
| [AqSolDB](aqsoldb/) | 8,763 | 1,751–1,754 | — | [AqSolDB](https://doi.org/10.1038/s41597-019-0151-1). Reported aqueous log S from multiple sources. |

Each count refers to molecules retained after curation. The validation fraction is about 20% of the development population. A dash indicates that this input supplies no separate test set. For iBenchmark and MolRep, the supplier test set stays outside the five development folds. Ames keeps its original fold IDs. Other splits preserve target quantiles for regression or class proportions for classification.

### Reproduce a run

Use Python 3.10.20 for `00_data`. The input notebooks ran with RDKit 2026.03.3, NumPy 1.26.4, pandas 2.3.3, scikit-learn 1.7.2, Matplotlib 3.5.3, Pillow 12.2.0, IPython and Papermill 2.7.0. A different RDKit version can change canonical SMILES, including stereochemical notation. Keep the generated SMILES, masks and atom indices together.

For the pairing, training and analysis notebooks, use Python 3.12.5 with the [training dependencies](../requirements.txt) and download the [CheMeleon encoder](https://zenodo.org/records/15460715/files/chemeleon_mp.pt) to `checkpoints/chemeleon_mp.pt`. The recorded examples used two CPU threads for PyTorch. In each environment, register a Jupyter kernel with `python -m ipykernel install --user --name NAME`. The example below uses `spire_data` and `spire_fit`, respectively.

### Example commands for ESOL

Set `XAI_CHEM_ROOT` to the SPIRE checkout. Local training uses the CPU. For Colab, mount the checkout and select a GPU runtime for notebooks 01 and 04. Both GPU notebooks use `cuda:0`. One process trains one candidate at a time by default.

```bash
set -e
export XAI_CHEM_ROOT="$PWD"
sample="test_sample/esol"
runs="$sample/output/executed_notebooks"
mkdir -p "$runs"
papermill "$sample/00_data_executed.ipynb" "$runs/00_data_executed.ipynb" -k spire_data
papermill "$sample/00_mmp_data_executed.ipynb" "$runs/00_mmp_data_executed.ipynb" -k spire_fit
papermill "$sample/01_training.ipynb" "$runs/01_training_executed.ipynb" -k spire_fit \
    -p STEP1_TRIALS 20 -p STEP2_TRIALS 20 -p WORKERS 1
for name in 02_analysis 03_physicochemical 04_ablation
do
    papermill "$sample/$name.ipynb" "$runs/${name}_executed.ipynb" -k spire_fit
done
papermill "$sample/02_analysis.ipynb" "$runs/02_analysis_executed.ipynb" -k spire_fit
```

ESOL and Ames include notebook 03. For the other six tasks, run 02 and 04 in sequence. For ESOL and Ames the final command repeats 02 to include the U and R fragment plots after 04 has fitted R. In 04, set `MMP_DEVICE` to the CPU host on which 00 computed the pairs. The executed pairing examples used a Mac.

### Model labels

| Label | Training objective in addition to prediction error | How settings are chosen |
|---|---|---|
| U | None | Step 1 chooses learning rate and weight decay. |
| R-mc | MMP core and difference losses, fragment consistency | Step 2 uses the selected optimizer and chooses both loss weights. |
| R-m | MMP core and difference losses | Disable the fragment term at the R-mc settings. |
| R | MMP core and difference losses, fragment consistency and positivity | Restore positivity at the R-mc settings. |

Lowercase suffixes name the retained penalties. Tables and plots use these labels. Saved keys `M` and `MC` denote R-m and R-mc. The case study of SGLT2 retains its original U and R objectives.

### What each notebook does

1. **00_data** assigns molecules to their folds, retains any supplier test partition and aligns atom labels to SMILES order. Missing atom annotations affect only metrics that require them.
2. **00_mmp_data** counts single and double cuts in the development molecules. It filters candidate records and checks the atom mapping. For each fold, both training endpoints must be training molecules. A validation pair must have two validation endpoints.
3. **01_training** fits a fixed GATv2 predictor on frozen CheMeleon features. Each candidate uses all five development folds. The learning curves and observed versus predicted plots show fold 0. Binary endpoints use the regression loss with 0/1 labels. The outputs are uncalibrated continuous scores.
4. **02_analysis** evaluates each model on its validation fold or on the supplier test set. The notebook reports the mean and sample standard deviation over five models. A separate table pools one held-out prediction per molecule or averages the five test predictions per molecule. Plots use the first model and show ten pairs drawn from its evaluation set. The two structures and both models share an atom contribution scale. Pair tables retain the atom positions. Only ESOL and Ames report BRICS and SMARTS summaries, using five-fold validation contributions. Those plots show U and R. Their CSV tables retain all four conditions.
5. **03_physicochemical** fits local Ridge models for ten ESOL pairs with large measured differences or ten Ames pairs with opposite labels in fold 0. The precomputed descriptors cover 20 molecules per task. Each parity plot uses the changed atoms. The two maps show all heavy atoms for the descriptors making the largest absolute contributions to the reconstructed B − A difference. Each refit leaves one changed atom out of the regression and evaluates the original regions. The pair count requires the same leading descriptor and sign in every refit. The refit table also reports how often the original descriptor keeps its sign, even if it loses first place. Two further rows compare the reconstructed difference with the original fit and with the observation. Pairs with more changed atoms contribute more refits. These selected examples cannot estimate how often the explanation succeeds in the full dataset.
6. **04_ablation** fits R-m and R for all five folds. It compares all four conditions and separates elapsed time from the sum of model durations. Each timing gives the device, number of units, total seconds and mean per unit. ESOL and Ames also report the recorded cost of obtaining seven descriptors on a Mac CPU, the cost of local fitting and the single-atom omission experiment.

### Optimization and continuation

- Each stage starts with five random proposals. Optuna's TPE sampler uses completed trials for later proposals. The first group finishes before the sixth proposal. `WORKERS` selects one, two or three candidate processes on the same device. Each process fits its five folds in order.
- Step 1 samples the learning rate from 0.00005 to 0.001 and weight decay from 0.00001 to 0.01, both on log scales. It chooses the lowest mean validation RMSE. Each fold estimates its own gradient scales from its training molecules. Step 2 samples `w_mmp` and `w_frag` independently on log scales from 0.01 to 0.90. Removing positivity leaves the SGLT2 consistency coefficient at 0.02597 before gradient scaling.
- Step 2 minimizes mean validation RMSE and the mean of the three gradient-scaled validation losses without multiplying them by the proposed weights. Select the lowest RMSE on the Pareto front, breaking ties by the auxiliary value and then the trial number. If any fold lacks validation MMPs or fragment occurrences, only RMSE is used. Atom reference labels never select a model.
- The epoch limits are 200 for U and 150 for R-mc, R-m and R. Stop after 50 epochs without improvement. Each fit selects its own best validation epoch. With both totals at 20, the two stages require 200 fits. The ablation adds ten more.
- The two trial counts specify completed totals. Continuing a completed 20-trial stage with 30 adds ten trials. Increasing the first total can change the winning optimizer. A new winner gets a separate calibration and Step 2 journal. Prior results remain in their original directories. Run one controller per study. Keep the same `RUN_DIRECTORY` across notebooks. For different data, splits or objectives, start with a fresh output directory.
- The same validation folds guide selection and provide descriptive cross-validation scores on tasks without a supplier test set. These scores do not estimate performance on an independent test set. On tasks with a supplier partition, the selected models evaluate those molecules only after optimization. Five predictions of the same test molecule count as one molecule in the ensemble table.

WISP agreement between prediction changes and substituent contributions measures internal consistency. Numerical benchmarks also assess atom errors and substituent-difference errors against their known values. Squared Pearson correlation is undefined when either variable is constant, even if other statistics can be calculated.

### Matched pairs and coverage

The data notebooks crop each molecular drawing before adding its label. The two structures in a pair keep the same orientation but can have different image scales. Red highlights mark the exchanged atoms.

The [ESOL data notebook](esol/00_mmp_data_executed.ipynb) shows how to read the counts. Each candidate records a pair of molecules, a shared core and a substitution. Multiple fragmentations can connect the same two molecules. Single and double cuts add up to the record count. The *distinct pairs* column counts each pair of endpoints once. Filtering applies the structural and target-difference criteria, then retains one representative per eligible molecule pair.

Coverage is the fraction of molecules in the indicated population that occur in at least one pair. Both partners must belong to that population. For ESOL, 895 of 1,110 molecules (80.6%) occur among 181,521 candidate records. After filtering, 804 (72.4%) occur in 9,610 pairs. In fold 0, only 6,153 pairs join two training molecules, covering 608 of 885 (68.7%). The 362 pairs in the validation partition cover 124 of 225 (55.1%). The local Ridge examples have additional selection criteria.

## Five earlier examples

[Other datasets](others/) retain the original seeded random split and fixed 100-epoch schedule for U and R. These examples use a smaller GCN and single cuts. They illustrate transfer of the workflow and are separate from the eight benchmarks.

## Data sources

The first notebook for each task links to the specific input files. Credit the original data providers when reusing them. The repository’s license for SPIRE code does not replace upstream terms. See the [iBenchmark notice](ibenchmark-LICENSE.txt), [AqSolDB notice](aqsoldb/LICENSE) and [MolRep project license](3mr/LICENSE.txt). The original MolRep `attributions.npz` is named `3mr_attributions.npz` here. The WISP tables retain the molecule identities and labels of the cited release.
