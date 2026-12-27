"""fp2a: sample mask, ring groups and matching with the candidate phases."""
import numpy as np
import pytest

from pf3dxrd import phase_identification as pid

DSMAX = 1.0


@pytest.fixture(scope="module")
def pixel_data(located):
    """Sample mask, d* histograms per pixel and their bin centres."""
    ds, cf = located
    n = len(ds.ybinedges)
    mask = pid.sample_mask(pid.pixel_image(cf, nx=n, ny=n), erode=1, doplot=True)
    peaks = pid.peaks_in_mask(cf, mask)
    edges = np.arange(0.05, DSMAX, 0.001)
    counts, inten, nx, ny = pid.pixel_dstar_matrix(cf, edges, mask=peaks, nx=n, ny=n)
    return mask, peaks, counts, inten, 0.5 * (edges[1:] + edges[:-1])


@pytest.fixture
def phases_with_rings(phases):
    for cs in phases:
        cs.compute_rings(DSMAX, wl=0.2845)
        cs.select_rings(top=20, reset=True)
    return phases


def test_mask_and_pattern(located, pixel_data):
    ds, cf = located
    mask, peaks, counts, inten, centres = pixel_data
    assert mask.any() and peaks.any()
    assert counts.shape == inten.shape == (mask.size, len(centres))
    for col, step in (("ds", 0.001), ("tth", 0.01)):
        x, y = pid.dstar_pattern(cf, step=step, mask=peaks, col=col)
        assert len(x) == len(y) and y.sum() > 0


def test_ring_groups(pixel_data, phases_with_rings):
    pytest.importorskip("sklearn")
    mask, _, counts, _, centres = pixel_data
    inside = mask.ravel()
    n = mask.shape[0]
    bins, ring_ds = pid.data_rings(counts, centres, quantile=0.99, nx=n, ny=n)
    hits = pid.ring_hits(counts, bins, strong=5)
    pmi = pid.ring_cooccurrence(hits[inside], min_rings=3)
    groups, eigenvalues = pid.group_rings(pmi, 3)
    assert len(groups) == len(ring_ds)
    assert pid.choose_n_groups(eigenvalues) >= 1
    assert set(pid.scan_ring_groups(pmi, [2, 3], H=hits[inside])) == {2, 3}
    scores = pid.ring_group_scores(hits, groups)
    assert scores.shape == (mask.size, 3)
    assert len(pid.best_pixels(scores, hits, groups, 0, n=5)) == 5
    match, unique = pid.match_ring_groups(ring_ds, groups, phases_with_rings)
    assert match.shape == unique.shape == (3, len(phases_with_rings))


@pytest.mark.parametrize("kernel_size", [1, pytest.param(3, marks=pytest.mark.xfail(
    strict=True, raises=ValueError,
    reason="occupancy_features: negative weight for a d* bin with peaks in all pixels"))])
def test_nmf_and_clusters(pixel_data, phases_with_rings, kernel_size):
    pytest.importorskip("sklearn")
    mask, _, counts, inten, centres = pixel_data
    inside = mask.ravel()
    keep, _ = pid.ring_bins(centres, phases_with_rings, top=10)
    n = mask.shape[0]
    pooled = pid.kernel_sum(counts, n, n, kernel_size)[inside][:, keep]
    features, idf = pid.occupancy_features(pooled)
    scan = pid.scan_ncomponents(features, [2, 3], centres[keep], phases_with_rings, idf=idf)
    assert len(scan[3]["pixel_phase"]) == inside.sum()
    assert len(pid.cluster_pixels(scan[3]["W"], 3)) == inside.sum()
    assert pid.ring_completeness(inten, centres, phases_with_rings).shape == (mask.size, len(phases_with_rings))
