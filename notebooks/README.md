# Scanning-3DXRD Friedel-pair pipeline: notebooks

Notebooks `fp0` to `fp5` process a scanning-3DXRD (s3DXRD) dataset by the Friedel-pair route. The peaks are segmented, the geometry is fitted, Friedel pairs are matched, then each pixel gets a phase, an orientation and a unit cell. Grains are built from these pixels, and strain and stress are computed last. The numbers give the order in which to run them. A `b` notebook is the batch (SLURM) version of the step before it.

## Overview

```
fp0  segment ──► fp0b fit geometry ──► fp1 / fp1b pair ──► fp2a phase id ──► fp2 phase map ──► fp3 / fp3b index ──► fp4 grains ──► fp5 strain / stress
```

| Step | Reads | Writes |
|---|---|---|
| fp0 segment | raw scans | dataset `<dsname>_dataset.h5`, sparse frames, `<dsname>_peaks_2d.h5`, `<dsname>_peaks_4d.h5`, peaks table |
| fp0b fit geometry | dataset, 4D peaks | `ds.y0`, `geometry_fpairs.par`, `pars.json`, `ds.parfile` (saved in the dataset) |
| fp1 / fp1b pair | `<dsname>_peaks_2d.h5` | pair columns `*_pair_id`, `quadruplet_id` in `<dsname>_peaks_2d.h5` |
| fp2a phase identification | peakfile, cif files (optional) | `<dsname>_phase_id.h5`: sample mask, ring groups and maps, candidate phases with their ring selections |
| fp2 phase map | peakfile, cif files | `phase_ids` in the peakfile, pixel map `<dsname>_xmap.h5` |
| fp3 / fp3b index | peakfile, pixel map | UBI, unit cell and indexing metrics in the pixel map, `indexing_options_<phase>.json` |
| fp4 grains | peakfile, pixel map | `grain_id` in the peakfile, grains and misorientation in the pixel map |
| fp5 strain / stress | pixel map(s) | `<dsname>_xmap_strain.h5`, `.vtr` |

### Peak files

Each dataset has **one** peakfile, `ds.col2dfile` (`<dsname>_peaks_2d.h5`). The steps add their columns to it: pairs (fp1, fp1b), `phase_ids` (fp2), `grain_id` (fp4). No peak is removed from it, so no copy of the peaks is kept on disk. The notebooks read it with `utils.load_peaks(ds, pksfile=None)`, which also loads `ds.parfile` and computes the geometry from the Friedel pairs. Every notebook has a `pksfile` parameter to read another file.

The only exception is when peaks are removed. fp1 with `filter_peaks`, or fp1b with `drop_unpaired`, writes the paired peaks to `<dsname>_peaks_2d_paired.h5` and leaves `<dsname>_peaks_2d.h5` unchanged. In that case, set `pksfile` to the `_paired.h5` file in the next notebooks.

Peak files can be very large: avoid copies of the table and extra columns. `utils.colf_to_hdf` writes one column at a time, with compact dtypes: int16 for `h, k, l, xi, yi, phase_ids`, int32 for the ImageD11 integer columns, `xyi` and `grain_id`, and int64 for `fp_id`, `quadruplet_id` and `*_pair_id`. In `'minimal'` mode it leaves out the columns that the geometry recomputes (`tth, eta, ds, gx, gy, gz, xl, yl, zl, sx, sy, xi, yi, ...`). It writes a temporary file and then renames it. `utils.add_column_to_hdf` writes a single column into the file without loading it.

### y0 and geometry

y0, the dty of the rotation axis, and the detector parameters are fitted once in fp0b and saved in the dataset (`ds.y0`, `ds.parfile`). All the other notebooks read them from the dataset; none of them sets y0.

## Running the notebooks

**Kernel.** Before running, select the **pf3dxrd** kernel in the kernel menu (top-right). It uses the pf3dxrd and ImageD11 versions installed by `setup_pf3dxrd_env.py` (pf3dxrd from `~/pf3dxrd/src`, and the FABLE-master ImageD11 in `~/.local`). Each notebook carries this note in its first cell, and `%autoreload 2` picks up pf3dxrd edits live.

**Parameters cell.** In each notebook, the first code cell is tagged `parameters`. It holds every setting that changes from one dataset to the next: dataset file, tolerances, flags. Nothing below it is specific to a dataset. Results are written only with `save = True`.

**ImageD11 version.** `IMAGED11_PATH` in the parameters cell (default `None`) picks which ImageD11 is used; the cell right after it sets it up before any import:
- `IMAGED11_PATH = None` → the ImageD11 installed in the environment (the FABLE-master version installed by `setup_pf3dxrd_env.py`, with `friedel_pairs` and `match_fpairs_s3dxrd`). Used by the notebook and by the SLURM jobs it submits.
- `IMAGED11_PATH = '/path/to/your/fork'` → a path to an ImageD11 checkout (e.g. your fork, or a specific FABLE-3DXRD checkout). It is loaded consistently (pf3dxrd and the notebook use the same copy) and passed to the SLURM jobs via `PYTHONPATH`.

To switch ImageD11 versions, change `IMAGED11_PATH` and **restart the kernel** before running (Python caches the loaded ImageD11, so an in-session change is not enough).

**Batch processing.** fp1b and fp3b submit one SLURM job per dataset. That is the preferred route for pairing and indexing: each job gets more CPUs and memory, and the Jupyter session does not need to stay open. For the other steps, use `run_papermill.ipynb`, described below.

## fp0 segmentation

Common to all s3DXRD routes (tomo, point-by-point, Friedel pairs). It builds the dataset from the raw scans, segments the frames into 2D peaks stored in a sparse file, then merges the 2D peaks into 4D peaks along omega and dty and builds the peaks table. Intensities can optionally be normalised to a monitor (e.g. a pico): `scale_factor_per_frame = ref / monitor_per_frame`, with `ref` from `ds.set_monitor(monitor_name, ref_value_func=np.mean)`.

If you change the segmentation options, copy them into the `options` of the parameters cell, so that papermill uses them too.

## fp0b fit geometry

A copy of `ImageD11/nbGui/S3DXRD/fit_geometry_fpairs.ipynb`; the method is explained in the notebook. It refines y0 and the detector parameters (y_center, z_center, tilt_x, tilt_y, tilt_z) from Friedel pairs of the 4D peaks: coarse y0 from the symmetry of the scan intensities, pairs and quadruplets, fine y0 from the quadruplets (360°) or from the sharpness of the eta-pair map (180°), then a least-squares fit of the detector. Run it with `save = True`: the next notebooks read y0 and the parfile from the dataset.

## fp1 Friedel pairs

`ImageD11.friedel_pairs.FriedelPairIndexer` matches three pair types:

- **omega pairs**: (g, ω) and (−g, ω + 180°), on mirror dty scans about y0. The source is located from the 2θ parallax.
- **eta pairs**: (g, η) and (−g, −η) at the same ω, on mirror η bins. Not for 180° acquisitions.
- **horizontal pairs**: g and its mirror about the horizontal plane, on minus-η bins.

Two or more pair types of the same reflection form a **quadruplet**.

For more than about 10 M peaks, a global search is far too slow. Instead, the peaks are split into **mirror chunks**: pairs of subsets that can hold each other's Friedel mates. Each chunk is matched on its own, in parallel, and the results are merged into the `<pair_type>_pair_id` columns. `extended_bin_search` also searches each chunk with its neighbours, to catch pairs across chunk edges. It is slower but more complete.

Tolerances (see `ImageD11.match_fpairs_s3dxrd.Options`):

- `tol_ang_g` (deg): angle between g1 and the expected direction of its mate.
- `tol_dg_rel`: relative difference of |g|, about 2 × sample radius / distance.
- `tol_eta` (deg): η tolerance.
- `k_neighbours`: number of candidates per peak (16 by default in the notebooks).
- `intensity_weight`: the matching cost is distance + w |ln(I1 / I2)|, so peaks of similar intensity are preferred (keep w <= 1; None: distance only). Preferred to a hard intensity limit (`tol_logI`).
- `assignment`: one-to-one matching, `'greedy'` (shortest cost first, fast) or `'optimal'` (smallest total cost, slower).
- `autoscale`: a pilot search sets the scales of the search space from the spread of true pairs.

Quadruplets are off by default in fp1 (`find_quadruplets`).

`update_geometry_fpairs` then recomputes 2θ, η and g of the paired peaks from their source position. It uses the first pair type found, in the order omega, eta, horizontal. The source maps and the 2θ histogram before and after this update check the pairing.

`filter_peaks` (off by default) removes the weak, small and high-d* peaks (detector corners) before pairing, and the unpaired peaks after it. The paired peaks then go to `_peaks_2d_paired.h5`.

**fp1b** (`fp1b_match_friedel_pairs_batch`) runs `ImageD11.match_fpairs_s3dxrd` on a list of datasets, with the same defaults as fp1 and the SLURM options (`memory_profile` records the memory used at each step). Output: the pair columns in `<dsname>_peaks_2d.h5`, plus a `friedel_pairs/` folder (log, plots, SLURM files) next to each dataset.

## fp2a phase identification

Finds out which phases are in the sample before phase mapping, with or without a list of candidate phases. Interactive: ring table, mask drawing and number of groups use ipywidgets (`%matplotlib ipympl`); with `interactive = False` the parameter values are used as they are (papermill).

- **Sample mask.** Automatic (`phase_identification.sample_mask`: smoothed log image of the located intensity, Otsu threshold, largest region, convex hull, eroded by `mask_erode`), or drawn by hand with `draw_mask = True` (ImageD11 `InteractiveMask`). Only the peaks in the mask are used.
- **d\* histogram** of the whole sample, Lorentz-corrected (`utils.lorentz_intensity`).
- **Ring table and selection.** For each candidate phase, `CS.compute_rings` lists the rings (hkl family, d\*, multiplicity, |F|^2, I = m |F|^2) and the `top_rings` strongest are active. `RingSelector` shows one tab per phase with a checkbox per ring and the d\* histogram with a band of +-`ds_tol` per active ring, coloured by phase, overlaps in grey. The selection is saved with the phase.
- **Le Bail check** (`do_pawley`, needs rietx and Python >= 3.11): Pawley fit of the two-theta pattern with the candidate phases. Only peak positions matter (spot intensities are not powder-like): misfit regions and unmatched peaks in the report point to a missing phase.
- **Number of phases without a phase list.** Rings are picked from the data (`data_rings`, 99th percentile over pixels, so rings of minor phases are kept). A pixel sees a ring when the ring stands out in it (`ring_hits`, `strong`). Rings of one phase appear together in the same pixels, whatever the grain orientation, so grouping the rings by co-occurrence (`ring_cooccurrence`, `group_rings`) gives one ring list per phase. The largest eigenvalue jump gives the number of major phases; minor phases show up at larger group counts as small groups (`k_scan`). Clustering the pixels directly gives grains, not phases.
- **Maps and matching.** Each pixel is scored by the fraction of each group's rings it sees (first-guess map, with a slider on the number of groups). `match_ring_groups` gives the fraction of each group's rings explained by each candidate phase; a group with no match is a candidate unknown phase, and the summed pattern of its best pixels (`best_pixels`) is the input for indexing.

Output (`save = True`): `<dsname>_phase_id.h5` in the analysis folder, with `sample_mask`, `ring_groups/` (ring d\*, groups, eigenvalues, scores and labels maps, best pixels and their patterns, match table) and `phases/<name>/rings` (full ring table with the active flags, for the phase mapping step).

## fp2 phase mapping

Gives each pixel of a 2D grid the dominant phase among a list of crystal structures. It assumes one dominant phase per pixel, so it is not suited to small inclusions. Map the main phases here, then look at the peaks left unassigned.

**Crystal structures.** `crystal_structure.CS` holds a phase loaded from a cif file. It is built on `diffpy.structure`, `Dans_Diffraction` and `orix`. Keep the cif files of all possible phases in one folder (`cif_dir`).

**Pixel map.** `pixelmap.Pixelmap` (xmap) stores data on a fixed 2D grid: phase ids, grain ids, U, number of peaks, and so on. It also holds the crystal structure of each phase. The grid comes from the dty range and step. It is similar to ImageD11's `TensorMap`, with grain mapping and plotting added, and `xmap.to_tensor_map()` converts it to a TensorMap. The pixel map file is itself in TensorMap layout (`TensorMap_main`, `TensorMap_<phase>` groups), readable with `TensorMap.from_h5`, so no separate TensorMap file is saved.

**Phase masks.** `find_strongest_bragg_peaks` simulates the powder pattern of each phase and keeps the `Nmax` strongest peaks, set by `Imin` and `prominence`. Each phase mask then selects the peaks within `tth_tol` of these 2θ positions. Masks can overlap. Check them on the 2θ-η plot and the d* histogram. If the predicted and observed rings do not match, the cif cell is often poorly fitted: index a small domain (fp3), write a cif with the refined cell, and reload it.

**Labelling.** For each pixel, or each `kernel_size` × `kernel_size` kernel, the phase that maximises the matched intensity is kept. Settings:

- `minpks`: minimum number of peaks in a pixel. Raise it with the kernel size.
- `min_confidence`: high (> 0.7) for 1 or 2 phases, much lower (< 0.2) with many phases.
- `chunksize`, `ncpu`: multiprocessing.

New xmap columns:

- `phase_map_completeness`: fraction of the pixel intensity matched by the phase.
- `phase_map_uniqueness`: peak overlap between phases, from 0 to 1, where 1 means no overlap.
- `phase_label_confidence`: combines the two.
- `Npks`: number of peaks.
- `phase_ids`: the `phase_id` of `xmap.phases.<phase>`.

Peaks get the `phase_ids` of their pixel. Unlabelled peaks keep `-1`, and so do unpaired peaks and peaks located outside the sample box. They all stay in the peakfile.

## fp3 local indexing

Indexes the orientation and unit cell of each pixel, one phase at a time, and writes the results into the pixel map. **fp3** tunes the options on a test area. **fp3b** then submits one SLURM job per dataset, using the options saved by fp3 in `indexing_options_<phase>.json`. The unit cell is read from the pixel map.

Options (`local_indexing.Options`):

| option | default | meaning |
|---|---|---|
| `hkltol1` | 0.05 | hkl tolerance, indexing |
| `hkltol2` | 0.03 | hkl tolerance, refinement |
| `useIntensity` | False | intensity score when choosing the best UBI (refinement) |
| `minpks`, `minpks_prop` | 10, 0.1 | minimum g-vectors for a UBI: `max(minpks, len(gvecs) * minpks_prop)` |
| `maxpks` | 5000 | maximum peaks for the first-round indexing |
| `frac_strong` | 0.9 | cumulative intensity fraction of the strong peaks used for indexing |
| `nrings`, `max_mult` | 10, 12 | number of hkl rings searched, maximum ring multiplicity |
| `ds_tol`, `cosine_tol` | 0.005, cos(89.5°) | ImageD11 indexer tolerances |
| `px_kernel_size` | 3 | kernel around the pixel (1: single pixel) |
| `symmetry`, `symmetrize_ubi` | 'cubic', True | lattice symmetry; return the symmetry-reduced UBI |
| `flipmats` | None | flip matrices (expert, see below) |
| `chunksize`, `ncpu` | 20, all but one | multiprocessing |

**Tuning.**

- **Starting values:** use loose tolerances (`hkltol1 = 0.1`, `hkltol2 = 0.08`), single pixels, no intensities, and the defaults for `minpks`, `maxpks`, `frac_strong` and `nrings`. Set `max_mult` for the symmetry: 24 can be fine for cubic but is too high for lower symmetries. A pixel should take 50 to 500 ms, and 1 s at most. If it is slower, reduce `maxpks`, then `nrings`. These only affect the first-stage indexing, which is by far the slowest part.
- **Noisy or incomplete map:**
  - Increase `px_kernel_size` to give more local context.
  - Increase `frac_strong`, `maxpks` or `hkltol1` to use more g-vectors.
  - Increase `nrings` to get more UBI candidates.
  - Set `useIntensity = True`.
- **Once the map looks right:** reduce `hkltol2` until the completeness degrades. Then check the map of `drlv2`: a radial increase, or a radial drop of `nindx`, is typical of samples larger than 2-3 mm. In that case, relax `hkltol2` a little. It is a trade-off between precision and consistency across the map.

**Output per pixel:** `(xyi, UBI, nindx, drlv2_mean, Iindx, indx_completeness, Icorrel)`.

- `xyi = xi + 10000 * yi` identifies the pixel.
- `UBI` is the refined best match.
- `nindx` is the number of g-vectors used.
- `drlv2_mean` is their mean drlv2.
- `Iindx` is the indexed intensity.
- `indx_completeness` is Iindx / Itot.
- `Icorrel` is the Pearson correlation between the observed and calculated intensities (from Dans_Diffraction). It is NaN without `useIntensity`.

`update_xmap(overwrite=True)` resets all pixels of the phase, so that all of them are indexed with the same options. With `overwrite=False`, only pixels not yet indexed are written. Pixels of other phases are never changed.

**flipmats.** For some trigonal and tetragonal phases, the lattice has a higher symmetry than the point group. Quartz is an example: a trigonal structure in a hexagonal lattice. The trigonal cell then fits the hexagonal lattice in two ways, 180° apart about c, and indexing cannot tell them apart from the lattice alone. To handle this:

1. Index in `'hexagonal'`.
2. Give the flips to test in `flipmats`. For quartz, these are `diag(1, 1, 1)` and `diag(-1, -1, 1)`.
3. Set `useIntensity = True`, so that intensities separate the two flips.
4. Set `symmetrize_ubi = False`. Otherwise, the result is mapped back to the hexagonal fundamental zone.

Each candidate UBI is then expanded to `flip.dot(ubi)` for every flip and scored.

## fp4 grains

- **Grain boundaries and labels.** `calcGrains` finds grain boundaries from misorientation, similar to MTEX `calcGrains`. A pixel is a boundary when its misorientation with a neighbour (left-right, top-bottom) is above `threshold_deg`. Grains are the connected domains of at least `min_grain_size` pixels. It runs one phase at a time and writes `gb_<phase>`, `gb_misorientation_<phase>` and `grain_id`. `add_grains_from_map` then creates the grain objects in `xmap.grains.dict`.
- **Plotting boundaries.** Plots take `show_gb=True`, with a phase, plus `gb_color` and `gb_res_fact`, a finer grid for thinner boundaries. `add_grain_boundaries` adds more boundary layers to an existing plot.
- **Denoising.** For noisy maps, `orientation.local_orientation_smooth_orix` smooths orientations before segmentation, for each phase in `phases_to_denoise`. It is very basic. The result goes to `U_smooth`, only within each phase mask, never over `U`.
- **Grain refinement.**
  1. `map_pks_to_grains` gives each peak the grain of its pixel.
  2. Each grain's peaks are merged by hkl, with outliers excluded.
  3. `refine_grain_ubis` fits the grain UBI.

  Use a large hkl tolerance here, to get the average orientation of grains with intragranular spread. Returned statistics: `completeness`, `mean_drlv2`, and `angle deviation` (the rotation from the averaged UBI). Only labelled peaks are used, and `grain_id` is written back to the peakfile.
- **Misorientation.** `calcKAM` gives the kernel average misorientation, computed per phase. Settings: `kernel size`; `threshold_deg`, which leaves out neighbours in other grains; `use_numba_acceleration`, which compares U matrices without crystal symmetry; and `mode`, mean or median. The per-phase maps are then merged into one `KAM` column. GROD is the misorientation from the mean grain orientation. Its axis is also returned in sample xyz, for slip-system analysis.

A DBSCAN alternative, clustering in orientation (+ position) space, is kept in `sandbox/fp4b_Grain_mapping_DBSCAN.ipynb`. It is better suited to 3D stacks or grain tracking. It is deprecated and needs updating to the current API.

## fp5 strain and stress

`grain_stress_fit` computes strain and stress over the indexed map. Strain is the finite (Seth-Hill, Green-Lagrange for m = 1) strain from `ImageD11.finite_strain`. Stress follows Hooke's law in Voigt notation, S = C · E, with `ImageD11.stress`. The module handles the tensor / Voigt conversions and the crystal / sample frames.

**Reference cell B0.** It may differ from the cell used for indexing. A median cell over the map is enough for relative variations. For absolute strain or stress, for example tension vs compression, B0 needs an accurate calibration. With `B0 = 'median'`, the median cell is made consistent with the space group (trigonal in the hexagonal setting).

**Reference frame.** For orthogonal axes (cubic, tetragonal, orthorhombic), the crystal frame is unambiguous. For lower symmetries, the orthonormal frame can be attached to the crystal axes in more than one way, so check it against the frame of the elastic constants. For quartz, see [ImageD11 #194](https://github.com/FABLE-3DXRD/ImageD11/issues/194). A wrong frame gives wrong stresses.

**Conventions.** In Voigt notation, the shear strains carry a factor 2. Engineering: tension positive. Geoscience: compression positive (`geological_convention`).

**Output columns.**

- `strain/stress_<frame>_<format>`: (N, 6) or (N, 3, 3) arrays.
- `_d`: deviatoric.
- `eigvals`, `eigvecs`: principal components.
- `P_hyd`, `vol`: hydrostatic stress, volumetric strain.
- `vM`: von Mises.
- `_g`: grain averages.

**Colour maps.** Use a diverging colour map for the strain and stress components (`RdBu`, `coolwarm`), with `CenteredNorm`. Use a sequential one for positive quantities such as von Mises.

Save the strain map with `save_mode='full'`, to `*_xmap_strain.h5`. For 3D stacks, the 2D maps are stacked and exported to a `.vtr` file for ParaView, using the helpers in the notebook.

## run_papermill

Runs one notebook over many datasets. papermill injects the given values into the `parameters` cell of the parent notebook and runs a new copy of it for each dataset. The parent notebook is not changed. Executed copies are saved only if `output_dir` is set.

```python
papermill.execute_notebook('fp4_grain_mapping.ipynb', output_path=None,
                           parameters={'dsfile': dsfile, 'save': True})
```

This is the route for fp0, fp2, fp4 and fp5, which have no SLURM script yet. The session must stay open while it runs. Use fp1b and fp3b for pairing and indexing.
