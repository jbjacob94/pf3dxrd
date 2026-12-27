# Pair Friedel 3DXRD (pf3dxrd)

`pf3dxrd` processes scanning 3D X-ray diffraction (s3DXRD) data pixel by pixel, using Friedel pairs. The method is described in [Jacob et al. 2024](https://doi.org/10.1107/S1600576724009634).

**Friedel pairs** are pairs of diffraction spots from the same lattice plane, (h,k,l) and (-h,-k,-l), seen at two rotation angles. Matching them locates the source of each diffraction event in the sample, directly from the peak positions on the detector. This gives:

- **Point-by-point processing**: peaks are indexed and mapped independently for each pixel of the sample, without a tomographic reconstruction of grain shapes from the sinogram.
- **Source-independent g-vectors**: g-vectors are computed from the pair, without assuming where in the sample the peak comes from. This removes an important source of error in the peak positions.

The full pipeline, from raw frames to phase, orientation, grain and strain / stress maps, is a series of Jupyter notebooks. It is written for ESRF ID11 data, but works with any s3DXRD dataset in the ImageD11 format.

`pf3dxrd` is built on [ImageD11](https://github.com/FABLE-3DXRD/ImageD11) (geometry, indexing, data management). The Friedel pair tools are now part of ImageD11 (`ImageD11.friedel_pairs`, `ImageD11.match_fpairs_s3dxrd`) and can be used on their own.

## Installation

```
python -m pip install git+https://github.com/jbjacob94/pf3dxrd.git
```

This also installs the ImageD11 version that pf3dxrd needs (see Dependencies). To install a given release, add its tag, e.g. `...pf3dxrd.git@v0.1.0`. To also install the packages used by the notebooks (jupyterlab, papermill, scikit-learn, uvw), add the `notebooks` extra.

For development, clone the repository and install it in editable mode, so that code changes are used without reinstalling:

```
git clone git@github.com:jbjacob94/pf3dxrd.git
cd pf3dxrd
python -m pip install -e ".[notebooks]"
```

Check the installed version with `pf3dxrd.__version__` or `pip show pf3dxrd`.

### On the ESRF cluster (Jupyter / SLURM)

The ESRF Jupyter-SLURM environment is served from a read-only CVMFS
filesystem, so a plain `pip install git+https://github.com/jbjacob94/pf3dxrd.git`
fails with `OSError: [Errno 30] Read-only file system`. The shared environment
also pins many packages (numba, scipy, nabu, tomoscan, ...) to `numpy < 2.x`,
while pf3dxrd needs `numpy >= 1.23.5`. The fix is to keep `numpy 1.26.4` in your
`~/.local` (identical to the shared environment) and register a dedicated
Jupyter kernel.

The simplest way is the `setup_pf3dxrd_env.py` script in this repository:

```
# run once per user
python setup_pf3dxrd_env.py                # S1: reuse the shared environment (fast)
python setup_pf3dxrd_env.py --venv         # S2: fully isolated virtual environment
```

- S1 pins `numpy==1.26.4` in `~/.local`, installs pf3dxrd (editable) + ImageD11
  from git, and registers a `pf3dxrd` Jupyter kernel. Select **pf3dxrd** in a
  notebook's kernel menu, then `from pf3dxrd import ...` works.
- S2 builds an isolated venv (`~/venvs/pf3dxrd`) and installs pf3dxrd + its
  dependencies into it, then registers the same `pf3dxrd` kernel. More
  self-contained, but downloads many packages.

For development, keep pf3dxrd as a git checkout (`~/pf3dxrd`) so you can edit,
commit and pull without re-running the setup: the kernel imports from
`~/pf3dxrd/src` (editable, live). The default `python3` kernel is left
untouched.

## Dependencies

The Friedel pair code (`ImageD11.friedel_pairs`, `ImageD11.match_fpairs_s3dxrd`) is on the ImageD11 master branch, but not yet in a PyPI release (2.1.3), so pip installs ImageD11 from [GitHub](https://github.com/FABLE-3DXRD/ImageD11). The other dependencies (orix, Dans_Diffraction, diffpy.structure, healpy, numba, ...) are listed in `pyproject.toml` and installed automatically.

On the ESRF Jupyter and SLURM nodes, the conda environments ship an older ImageD11. The notebooks therefore load ImageD11 from a git checkout (`IMAGED11_PATH`, `CHECKOUT_PATH` in their parameters cell). SLURM jobs submitted from pf3dxrd run with the same Python, ImageD11 and pf3dxrd as the session that submitted them.

## Pipeline

The notebooks in `notebooks/` run the pipeline. [notebooks/README.md](notebooks/README.md) describes each step, its parameters and its outputs.

| Notebook | Step |
|---|---|
| fp0 | segment the peaks, create the dataset |
| fp0b | fit y0 and the detector geometry from Friedel pairs (saved in the dataset) |
| fp1 / fp1b | match Friedel pairs (fp1b: one SLURM job per dataset) |
| fp2a | phase identification: d* histogram, Le Bail check, number of phases and their rings |
| fp2 | phase map |
| fp3 / fp3b | pixel-by-pixel indexing (fp3b: SLURM) |
| fp4 | grains, misorientation, KAM |
| fp5 | strain and stress |
| run_papermill | run a notebook on many datasets |

Each notebook starts with a `parameters` cell, so it can also run with papermill. Results are written only with `save = True`.

**Conventions**

- One peakfile per dataset, `<dsname>_peaks_2d.h5` (`ds.col2dfile`). The steps add their columns to it (pairs, `phase_ids`, `grain_id`). A new file, `<dsname>_peaks_2d_paired.h5`, is written only when peaks are removed.
- y0 and the detector geometry are fitted once, in fp0b, and read from the dataset by every other step.
- Maps are plotted with sample x (sx) to the right and sample y (sy) up, as `ImageD11.sinograms.tensor_map.TensorMap.plot`. `Pixelmap.to_tensor_map` keeps this orientation.

## Modules

```python
from pf3dxrd import pixelmap, local_indexing
```

- `crystal_structure`: crystal structure of a phase, loaded from a cif file
- `peak_mapping`: peak-to-pixel and peak-to-grain labels
- `phase_mapping`: phase map on the pixel grid (`PhaseMapper`)
- `local_indexing`: pixel-by-pixel indexing and refinement, in parallel or as SLURM jobs
- `refine_ubi`: UBI refinement from a selection of g-vectors (merging by hkl, intensity scores)
- `pixelmap`: `Pixelmap`, data on a 2D pixel grid (orientation, strain, indexing metrics), with plots, export to TensorMap and hdf5 (file in TensorMap layout)
- `orientation`: grain boundaries, misorientation, KAM, GROD
- `grain_stress_fit`: strain and stress with `ImageD11.stress.EpsSigSolver`
- `utils`: peakfile load / save with compact dtypes, Friedel pair reconstructions and other helpers

Each function has a NumPy-style docstring. There is no separate API documentation yet.

## Known issues

- Friedel pair relocation uses only the centroid of each peak on the detector, and puts the diffracting source at a single point in the sample. A real spot has a 2D intensity profile, and its source has a 3D distribution (grain boundaries, beam path across the grain, orientation and strain gradients). Using the full intensity profiles needs forward modelling, which this method does not do.
- Pixel maps assume a square grid (`nx = ny`).

## Citation

If you use pf3dxrd, please cite [Jacob et al. 2024](https://doi.org/10.1107/S1600576724009634).

## License

pf3dxrd is released under the GNU General Public License, version 3. See [LICENSE](LICENSE).

## Credits

Jean-Baptiste Jacob (jbjacob94)

## Contact

jeanbaptiste.jacob94@gmail.com
