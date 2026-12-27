"""fp1: pairing, peakfile saving, pixel labels and peak selection."""
import h5py
import numpy as np
import ImageD11.columnfile
import ImageD11.sinograms.dataset

from pf3dxrd import peak_mapping, utils


def test_pairs_saved_and_geometry_updated(located):
    ds, cf = located
    assert "omega_pair_id" in cf.titles
    assert (cf.omega_pair_id >= 0).any()
    in_map = cf.xyi >= 0
    assert in_map.any()
    for col in ("tth", "eta", "ds", "gx", "gy", "gz", "sx", "sy"):
        assert np.isfinite(cf.getcolumn(col)[in_map]).all(), col


def test_save_modes(located, tmp_path):
    ds, cf = located
    for mode in ("minimal", "full"):
        out = str(tmp_path / (mode + ".h5"))
        utils.save_peaks(cf, ds, out, save_mode=mode)
        cf2 = ImageD11.columnfile.columnfile(out)
        assert cf2.nrows == cf.nrows
        expected = [t for t in cf.titles if mode == "full" or t not in utils.HDF_MINIMAL_EXCLUDE]
        assert sorted(cf2.titles) == sorted(expected)
        np.testing.assert_array_equal(cf2.omega_pair_id, cf.omega_pair_id)


def test_write_rows_and_columns_in_place(located, tmp_path):
    ds, cf = located
    out = str(tmp_path / "a.h5")
    utils.save_peaks(cf, ds, out, rows=np.arange(100))
    utils.save_peaks(cf, ds, out, rows=np.arange(100, 150), append=True)
    utils.add_column_to_hdf(out, "grain_id", np.arange(10), rows=np.arange(20, 30))
    copy = str(tmp_path / "b.h5")
    for _ in range(2):   # new file, then append
        utils.hdf_copy_rows(out, copy, np.arange(25))
    with h5py.File(copy, "r") as h:
        g = h[list(h)[0]]
        np.testing.assert_array_equal(g["omega"][:25], cf.omega[:25])
        np.testing.assert_array_equal(g["grain_id"][()], np.tile(np.r_[np.full(20, -1), np.arange(5)], 2))


def test_filter_and_merge(located):
    ds, cf = located
    half = cf.sx > np.nanmedian(cf.sx)
    a, b = utils.select_subset(cf, half), utils.select_subset(cf, ~half)
    assert utils.merge_peakfiles([a, b]).nrows == cf.nrows
    assert "eta" not in utils.dropcolumn(a, "eta").titles


def test_peak_selection_by_pixel(located):
    """The searchsorted selections give the same rows as a direct search."""
    ds, cf = located
    xyi = np.sort(cf.xyi.astype(int))
    pixels = np.unique(xyi[xyi >= 0])[::7][:40]
    expected = np.flatnonzero(np.isin(xyi, pixels))
    np.testing.assert_array_equal(peak_mapping.pks_inds(xyi, pixels), expected)
    np.testing.assert_array_equal(peak_mapping.pks_inds_fast(xyi, pixels), expected)
    px = int(pixels[20])
    kernel = [px + i + 10000 * j for i in (-1, 0, 1) for j in (-1, 0, 1)]
    np.testing.assert_array_equal(np.sort(peak_mapping.pks_from_px(xyi, px, kernel_size=3)),
                                  np.flatnonzero(np.isin(xyi, kernel)))


def test_reconstructions(located):
    ds, cf = located
    bins = ds.ybinedges - ds.y0
    fig, image = utils.friedel_recon(cf, bins, bins, mask=np.isfinite(cf.sx), norm=True)
    assert image.shape == (len(bins) - 1, len(bins) - 1)
    fig, sino, recon = utils.iradon_recon(cf, ds)
    assert sino.shape == (len(ds.ybincens), len(ds.obincens))
    assert np.isfinite(recon).all()
