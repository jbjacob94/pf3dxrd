# Changelog

All notable changes to pf3dxrd are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/); versions follow PEP 440 and are
tagged `v0.1.0`, `v0.2.0`, ...

## [Unreleased]

### Changes in progress
- (next milestone: v0.2.0)
- pixelmap: grid stores y0, bin0 and dty_unit (from the dataset, saved as grid
  attributes) to place the map in sample coordinates; maps reshaped (ny, nx)
  so non-square grids work; old maps with phase_id / grain_id columns load as
  phase_ids / grain_ids.
- pixelmap plots: imshow (same orientation, x right / y up; maps rasterized in
  svg), origin on the rotation axis (y0); scalebar=True: scale bar + x / y
  labels, scalebar=False: axes with ticks in um; one shared drawing helper for
  plot, plot_strain_stress, plot_ipf_orientation and add_grain_boundaries;
  categorical phase_ids colours (cs.color, else tab10, or a custom cmap); new
  plot_maps for several columns or phases in one figure.
- pixelmap: class renamed SampleMap (Pixelmap kept as alias). New hdf5 layout
  (format_version 2): TensorMap_main (ImageD11 TensorMap maps, readable with
  TensorMap.from_h5), grid (incl. xi, yi, xyi), phases, grains (one table).
  U and unitcell are computed from UBI on load, not saved. Old files load
  as before and are converted in memory (UBI = 0 -> NaN); convert_xmap writes
  the new format.
- SampleMap layers: phase-specific columns (add_layer_data, get_layer_data),
  saved in TensorMap_<phase> with the layer attributes; plot(prop, phase=...)
  plots the layer column when there is one. Phase ring tables
  (cs.rings_to_hdf / rings_from_hdf, if available) saved in phases/<name>/rings.

## [v0.1.0] - 2026-12-21

### Added
- pf3dxrd: pixel-by-pixel processing of scanning-3DXRD data using Friedel pairs.
- Full notebook pipeline (fp0 -> fp5) plus a `run_papermill` batch driver for
  many datasets.
- Nb: every notebook sets `kernelspec` to `pf3dxrd`, shows a "select the pf3dxrd
  kernel" note, and enables `%autoreload 2`.
- `pf3dxrd` package (src layout): `crystal_structure`, `peak_mapping`,
  `phase_mapping`, `local_indexing`, `refine_ubi`, `pixelmap`, `orientation`,
  `grain_stress_fit`, `utils`.
- Friedel-pair functionality on ImageD11 master (`ImageD11.friedel_pairs`,
  `ImageD11.match_fpairs_s3dxrd`), pinned to
  `ImageD11 @ git+https://github.com/FABLE-3DXRD/ImageD11.git@master`.
- ESRF cluster setup: `setup_pf3dxrd_env.py` (S1: reuse the shared ESRF
  environment; S2 `--venv`: isolated venv), which installs pf3dxrd editable +
  ImageD11, pins `numpy==1.26.4`, and registers a `pf3dxrd` Jupyter kernel.
- Dataset/geometry conventions and peakfile column layout documented in
  `notebooks/README.md`.

## License

pf3dxrd is released under the GNU General Public License, version 3.
