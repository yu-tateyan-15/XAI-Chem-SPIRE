# Molecular dynamics examples

The data correspond to the three ligands in Fig. 10 and Supporting Information Section 7: dapagliflozin, Analog 1 (1214), and Analog 2 (1244). Each was simulated in a bound and solvated state for one 100 ns trajectory per state.

Each ligand and state directory contains:

- `initial.gro.gz`: the full, prepared GROMACS coordinate file used to initialize the run, compressed losslessly.
- `job/`: the saved minimization, equilibration, and production MDPs and the associated run configuration. The run directory is expressed relative to the example. The run configuration records parameters for the original pipeline.
- `frames/`: saved ligand frames at the minimum and maximum bonded potential energies. The bound folders also contain the final 100 ns protein–ligand coordinates with bulk solvent and membrane omitted.

The corresponding author can provide the complete trajectories, input topologies, and analysis files on reasonable request. The example frames illustrate the saved geometries. Recalculating RMSF and window-averaged energies requires the full trajectories and analysis inputs.
