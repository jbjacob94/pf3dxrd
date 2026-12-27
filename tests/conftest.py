"""
Shared fixtures: the pipeline is run once per session, step by step, on a temporary
copy of the granite extract. Each step reads the files saved by the previous one:

    granite -> paired (fp1) -> mapped (fp2) -> indexed (fp3)

They only check that the code runs; the results are not a ground truth.
"""
import os
import shutil

os.environ["MPLBACKEND"] = "Agg"   # no display; also for the subprocesses

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest

import ImageD11.columnfile
import ImageD11.friedel_pairs as fp
import ImageD11.sinograms.dataset

from pf3dxrd import crystal_structure, local_indexing, peak_mapping, phase_mapping, pixelmap, utils

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "granite")
DSNAME = "SI3_DT360Z5480"
PHASES = ["quartz", "orthoclase", "oligoclase", "biotite", "magnetite"]
INDEXED_PHASE = "magnetite"   # fewest pixels: fast
TTH_MAX = 16.5


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="session")
def granite(tmp_path_factory):
    """Dataset file in a temporary copy of the granite extract, with peaks not paired yet."""
    folder = str(tmp_path_factory.mktemp("granite") / "data")
    shutil.copytree(DATA, folder)
    dsfile = os.path.join(folder, DSNAME + "_dataset.h5")
    with h5py.File(dsfile, "a") as h:
        h.attrs["analysispath"] = folder
        h.attrs["parfile"] = os.path.join(folder, "pars.json")
    with h5py.File(os.path.join(folder, DSNAME + "_peaks_2d.h5"), "a") as h:
        peaks = h[list(h)[0]]
        for col in ("omega_pair_id", "xyi"):   # columns added by the pipeline
            del peaks[col]
    return dsfile


@pytest.fixture(scope="session")
def paired(granite):
    """fp1: omega pairs, saved in the peakfile. Returns the dataset file."""
    ds = ImageD11.sinograms.dataset.load(granite)
    cf = utils.load_peaks(ds, update_geometry=False)
    cf.updateGeometry()
    indexer = fp.FriedelPairIndexer(cf, ImageD11.sinograms.dataset.load(granite),
                                    tol_ang_g=1.0, tol_dg_rel=0.04, tol_eta=0.5, k_neighbours=16,
                                    intensity_weight=0.3, assignment="greedy", autoscale=True)
    indexer.set_peak_subsets(n_eta_bins=360, y0=ds.y0)
    indexer.match_friedel_pairs_by_chunks(chunk_type="scans", n_eta_bins=360, extended_bin_search=True,
                                          drop_unpaired=False, reset_psub=False, doplot=False, n_workers=2)
    utils.save_peaks(cf, ds)
    return granite


@pytest.fixture(scope="session")
def located(paired):
    """Dataset and peaks after fp1, with geometry from the pairs and pixel labels. Do not modify."""
    ds = ImageD11.sinograms.dataset.load(paired)
    cf = utils.load_peaks(ds)
    outside = ~((np.abs(cf.sx) <= ds.ymax - ds.y0) & (np.abs(cf.sy) <= ds.ymax - ds.y0))
    cf.sx[outside] = np.nan
    cf.sy[outside] = np.nan
    peak_mapping.add_pixel_labels(cf, ds)
    return ds, cf


@pytest.fixture
def phases():
    """The five phases, from their cif files."""
    return [crystal_structure.load_CS_from_cif(os.path.join(DATA, "cif", name + ".cif"), name=name, pid=i)
            for i, name in enumerate(PHASES)]


def make_mapper(ds, cf, phases, h5name):
    """PhaseMapper with phase masks, ready for labelling (fp2)."""
    xmap = pixelmap.create_from_dataset(ds, h5name=h5name)
    for cs in phases:
        xmap.phases.add_phase(cs.name, cs)
    mapper = phase_mapping.PhaseMapper(cf, ds, xmap, CS_list=phases)
    mapper.find_strongest_bragg_peaks_all(0, TTH_MAX, Nmax=90, Imin=0.001, prominence=0.001)
    mapper.compute_phase_mask_all(tth_max=TTH_MAX, tth_tol=0.022)
    mapper.get_ready_for_phase_labeling()
    mapper.kernel_size = 3
    mapper.minpks = 200
    mapper.min_confidence = 0.1
    mapper.ncpu = 2
    return mapper


@pytest.fixture(scope="session")
def mapped(located, paired):
    """fp2: phase labels, saved in the peakfile and in a new pixel map. Returns the dataset file."""
    ds, cf = located
    cf = cf.copy()
    folder = os.path.dirname(paired)
    phases = [crystal_structure.load_CS_from_cif(os.path.join(folder, "cif", name + ".cif"), name=name, pid=i)
              for i, name in enumerate(PHASES)]
    mapper = make_mapper(ds, cf, phases, os.path.join(folder, DSNAME + "_xmap.h5"))
    mapper.label_phase(parallelize=True)
    mapper.results_to_xmap()
    utils.save_peaks(cf, ds, exclude=mapper.phases.pnames + ["overlap", "assigned"])
    mapper.pixelmap.save_to_hdf5()
    return paired


def make_options(cs):
    """Indexing options for INDEXED_PHASE."""
    opts = local_indexing.Options()
    opts.setsymmetry("cubic")
    opts.unitcell = cs.to_ImageD11_unitcell()
    opts.hkltol1 = 0.12
    opts.hkltol2 = 0.08
    opts.max_mult = 48
    opts.chunksize = 5
    opts.ncpu = 2
    return opts


def gvectors(cf):
    """g-vector table for indexing, sorted by pixel (as in the fp3 notebook)."""
    gvd = {name: cf.getcolumn(name) for name in "gx gy gz xyi".split()}
    gvd["norm_intensity"] = utils.lorentz_intensity(cf)
    table = ImageD11.columnfile.colfile_from_dict(gvd)
    table.sortby("xyi")
    return table


@pytest.fixture(scope="session")
def to_index(mapped):
    """Inputs of the indexing of INDEXED_PHASE: parfile, g-vectors, phase, options, pixels."""
    xmap, cf, cs = local_indexing.load_data(mapped, INDEXED_PHASE)
    pixels = xmap.xyi[xmap.phase_ids == cs.phase_id].astype(int)
    parfile = ImageD11.sinograms.dataset.load(mapped).parfile
    return parfile, gvectors(cf), cs, make_options(cs), pixels


@pytest.fixture(scope="session")
def indexed(mapped, to_index):
    """fp3: pixel map with INDEXED_PHASE indexed, and the raw results. Do not modify."""
    parfile, gv, cs, opts, pixels = to_index
    results = local_indexing.run_indexing_parallel([(px, opts) for px in pixels], gv, opts, parfile, cs)
    xmap = pixelmap.load_from_hdf5(mapped.replace("_dataset.h5", "_xmap.h5"))
    local_indexing.update_xmap(xmap, pixels, results, INDEXED_PHASE)
    return xmap, results
