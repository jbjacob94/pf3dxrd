# Westerly granite test data

Extract of the scanning-3DXRD dataset SI3_DT360Z5480: 20 x 20 pixels (xi 72 to 91,
yi 32 to 51) of the 110 x 110 map, five phases.

- `SI3_DT360Z5480_peaks_2d.h5`: the 270432 peaks located in these pixels, already
  paired (omega pairs, `omega_pair_id`), in the format of `utils.colf_to_hdf`.
- `SI3_DT360Z5480_dataset.h5`: ImageD11 dataset (full omega / dty bins, y0). File paths
  are relative to this folder: run from here, or set `ds.parfile` and `ds.col2dfile`.
- `pars.json`, `geometry_fpairs.par`, `SI3.par`: detector geometry and quartz cell.
- `cif/`: quartz, orthoclase, oligoclase, biotite, magnetite. `orthoclase_orig_C-1.cif`
  and `oligoclase_orig.cif` are the files before their symmetry was corrected.
