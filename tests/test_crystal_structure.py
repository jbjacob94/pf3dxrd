"""Phases from cif files, and their ring tables."""
import os
import warnings

import h5py
import numpy as np
import pytest

from conftest import DATA
from pf3dxrd import crystal_structure


@pytest.mark.parametrize("cif", sorted(os.listdir(os.path.join(DATA, "cif"))))
def test_load_cif(cif):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # inconsistent or non-standard cif files: a warning, not an error
        cs = crystal_structure.load_CS_from_cif(os.path.join(DATA, "cif", cif), name="p", pid=12)
        uc = cs.to_ImageD11_unitcell()
    assert cs.spg_no > 0
    uc.makerings(0.5)
    assert len(uc.ringds) > 0
    cs.get_ipfkey()
    print(cs)


def test_ring_table(phases, tmp_path):
    for cs in phases:
        rings = cs.compute_rings(1.0, wl=0.2845)
        n = len(rings["ds"])
        assert n > 0 and all(len(v) == n for v in rings.values())
        assert cs.select_rings(top=5, reset=True) == 5
        assert cs.select_rings(hkl=[rings["hkl"][0].split("; ")[0]], active=False) in (4, 5)
        assert len(cs.active_ds()) == rings["active"].sum()
        cs.show_rings(n=10, sort="I", wl=0.2845)
        with h5py.File(str(tmp_path / (cs.name + ".h5")), "w") as h:
            cs.rings_to_hdf(h)
            other = cs.copy()
            other.rings_from_hdf(h)
        for key in rings:
            np.testing.assert_array_equal(other.rings[key], cs.rings[key])


def test_powder_pattern(phases):
    for cs in phases:
        cs.compute_powder_spec(0.2845, 0, 16.5, doplot=True)
        cs.find_strongest_peaks(Imin=0.001, Nmax=20, prominence=0.001, doplot=True)
        assert 0 < len(cs.strong_peaks[0]) == len(cs.strong_peaks[1]) <= 20
