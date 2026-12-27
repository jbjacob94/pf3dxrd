"""fp3 / fp3b: indexing options, indexing of pixels, batch run."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from conftest import DSNAME, INDEXED_PHASE
from pf3dxrd import local_indexing, pixelmap, refine_ubi


def test_options_roundtrip(tmp_path):
    opts = local_indexing.Options()
    opts.setsymmetry("trigonal")
    opts.hkltol1 = 0.123
    opts.flipmats = [np.eye(3), np.diag([-1.0, -1.0, 1.0])]
    path = str(tmp_path / "options.json")
    opts.save(path)
    loaded = local_indexing.Options.load(path)
    assert loaded.to_dict() == opts.to_dict()
    assert len(loaded.sym.group) == len(opts.sym.group)
    print(opts, repr(opts))


@pytest.mark.parametrize("intensity, flipmats", [(False, None), (True, None),
                                                 (True, [np.eye(3), np.diag([-1.0, -1.0, 1.0])])])
def test_index_one_pixel(to_index, intensity, flipmats):
    parfile, gv, cs, opts, pixels = to_index
    opts = local_indexing.Options()
    opts.__dict__.update(to_index[3].__dict__)
    opts.useIntensity, opts.flipmats = intensity, flipmats
    with local_indexing.indexing_context(parfile, gv, cs):
        res = local_indexing.pixel_ubi_fit((pixels[len(pixels) // 2], opts), loginfo=True)
        empty = local_indexing.pixel_ubi_fit((0, opts))   # pixel without peaks
    assert res[1].shape == (3, 3)
    assert len(res) == len(empty) == 7
    assert np.isnan(empty[1]).all()


def test_parallel_indexing_and_map_update(to_index, indexed):
    pixels = to_index[4]
    xmap, results = indexed
    assert sorted(results) == sorted(pixels)
    for col in ("nindx", "drlv2", "indx_completeness", "intensity", "Icorrel", "U", "UBI", "unitcell"):
        assert len(xmap.get(col)) == len(xmap.xyi)
    phase = xmap.get_phase_mask(INDEXED_PHASE)
    assert (xmap.nindx[phase] > 0).any()
    assert (xmap.nindx[~phase] <= 0).all()   # other phases not touched
    stats, fig = refine_ubi.compute_refinement_stats(results)
    assert stats["nindx"] is not None


def test_refine_pixels(to_index, indexed, located, mapped):
    xmap = indexed[0].copy()
    _, cf, _ = local_indexing.load_data(mapped, INDEXED_PHASE)
    cf.sortby("xyi")
    stats, fig = xmap.refine_px_ubis(INDEXED_PHASE, cf, hkl_tol=0.08, useInts=True, kernel_size=3, ncpu=2)
    assert (xmap.nindx[xmap.get_phase_mask(INDEXED_PHASE)] > 0).any()


def test_batch_script_run(to_index, mapped, tmp_path):
    """local_indexing.py run as a command, as in the SLURM jobs. Works on a copy of the pixel map."""
    options = str(tmp_path / "options.json")
    to_index[3].save(options)
    xmapfile = str(tmp_path / (DSNAME + "_xmap.h5"))
    shutil.copy(mapped.replace("_dataset.h5", "_xmap.h5"), xmapfile)
    run = subprocess.run([sys.executable, local_indexing.__file__, "-dsfile", mapped, "-pname", INDEXED_PHASE,
                          "-xmapfile", xmapfile, "-indexing_pars", options],
                         capture_output=True, text=True, cwd=str(tmp_path))
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
    assert "[ERROR]" not in run.stdout
    xmap = pixelmap.load_from_hdf5(xmapfile)
    assert (xmap.nindx[xmap.get_phase_mask(INDEXED_PHASE)] > 0).any()
    assert os.path.exists(xmapfile.replace("xmap.h5", "indx_stats.svg"))
    assert os.listdir(str(tmp_path / "XMAP_PLOTS"))


def test_slurm_script(mapped):
    """The batch script is written, not submitted."""
    script = local_indexing.prepare_bash_script("peaks.h5", "xmap.h5", mapped, "pars.json", INDEXED_PHASE,
                                                "options.json", local_indexing.Options())
    subprocess.run(["bash", "-n", script], check=True)
    with open(script) as f:
        text = f.read()
    for word in (mapped, "-pname    " + INDEXED_PHASE, "options.json", local_indexing.__file__):
        assert word in text
