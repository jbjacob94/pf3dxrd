"""Pixel map files, export and plots."""
import h5py
import numpy as np
import pytest

from conftest import INDEXED_PHASE
from pf3dxrd import pixelmap


def assert_same_maps(a, b, skip=()):
    assert a.phases.pnames == b.phases.pnames
    for col in a.titles():
        if col not in skip:
            np.testing.assert_allclose(b.get(col), a.get(col), atol=1e-9, err_msg=col)


@pytest.mark.parametrize("mode", ["minimal", "full"])
def test_save_and_reload(indexed, tmp_path, mode):
    xmap = indexed[0].copy()
    cs = xmap.phases.get(INDEXED_PHASE)
    cs.compute_rings(0.8)
    cs.cif_path = "/moved/file.cif"   # reloaded from the copy saved in the map
    xmap.add_layer_data(INDEXED_PHASE, np.arange(len(xmap.xyi)), "score", threshold=0.3)
    out = str(tmp_path / "SI3_xmap.h5")
    xmap.save_to_hdf5(out, save_mode=mode)
    new = pixelmap.load_from_hdf5(out)
    assert_same_maps(xmap, new)
    np.testing.assert_array_equal(new.get_layer_data(INDEXED_PHASE, "score"), np.arange(len(xmap.xyi)))
    assert new.layers[INDEXED_PHASE].attrs["threshold"] == 0.3
    assert len(new.phases.get(INDEXED_PHASE).rings["ds"]) == len(cs.rings["ds"])
    assert new.grid.extent() == xmap.grid.extent()


def test_old_file_format(indexed, tmp_path):
    """Flat columns at the file root, phase_id / grain_id names, UBI = 0 when not indexed."""
    xmap = indexed[0]
    old = str(tmp_path / "old_xmap.h5")
    with h5py.File(old, "w") as h:
        h["grid/xbins"], h["grid/ybins"] = xmap.grid.xbins, xmap.grid.ybins
        h["grid"].attrs.update(pixel_size=xmap.grid.pixel_size, pixel_unit="um")
        for name, cs in xmap.phases.as_dict().items():
            g = h.create_group("phases/" + name)
            g.attrs.update(pid=cs.phase_id, cif_path="/moved/file.cif")
            g["cif_file"] = np.array(cs.cif_file, dtype="S")
        h["phase_id"], h["grain_id"] = xmap.phase_ids, xmap.grain_ids
        h["UBI"], h["nindx"] = np.nan_to_num(xmap.UBI), xmap.nindx
    new = pixelmap.convert_xmap(old)
    np.testing.assert_array_equal(new.phase_ids, xmap.phase_ids)
    np.testing.assert_array_equal(np.isnan(new.UBI), np.isnan(xmap.UBI))
    assert_same_maps(new, pixelmap.load_from_hdf5(str(tmp_path / "old_xmap_v2.h5")))


def test_edit_map(indexed):
    xmap = indexed[0].copy()
    xmap.update_pixels("Npks", [7, 8], xyi_indx=xmap.xyi[[3, 5]])
    np.testing.assert_array_equal(xmap.Npks[[3, 5]], [7, 8])
    xmap.rename_data("Npks", "n")
    grid = xmap.as_grid()
    assert grid.UBI.shape == xmap.grid.shape_yx + (3, 3)
    grid.flatten()
    assert_same_maps(xmap, grid)
    only = xmap.filter_by_phase(INDEXED_PHASE)
    assert only.phases.pnames == ["notIndexed", INDEXED_PHASE]


@pytest.mark.parametrize("phase", [INDEXED_PHASE, pytest.param(None, marks=pytest.mark.xfail(
    strict=True, raises=AttributeError,
    reason="no IPF colours for a phase in a non-standard setting (oligoclase, C-1)"))])
def test_export_tensor_map(indexed, phase):
    xmap = indexed[0] if phase is None else indexed[0].filter_by_phase(phase)
    tmap = xmap.to_tensor_map()
    assert tmap.maps["UBI"].shape == (1,) + xmap.grid.shape_yx + (3, 3)


def test_plots(indexed, tmp_path):
    xmap = indexed[0].copy()
    xmap.h5name = str(tmp_path / "SI3_xmap.h5")
    xmap.plot("phase_ids", save=True)
    xmap.plot("nindx", phase=INDEXED_PHASE, autoscale=True, smooth=True, mf_size=3, scalebar=False)
    xmap.plot(lambda x: x.Npks, alpha_scale="phase_map_completeness", bad_px_mask=xmap.Npks < 200)
    xmap.plot_maps(["Npks", "phase_map_completeness"])
    xmap.plot_maps("Npks", ["quartz", "biotite"])
    xmap.plot_ipf_orientation(INDEXED_PHASE, ipf_directions="xyz", save=False)
    assert list((tmp_path / "XMAP_PLOTS").iterdir())
