"""fp2: phase masks, labelling and outputs."""
import numpy as np
import ImageD11.columnfile
import ImageD11.sinograms.dataset

from conftest import DSNAME, PHASES, make_mapper
from pf3dxrd import pixelmap


def test_serial_and_parallel_labelling_agree(located, phases, tmp_path):
    ds, cf = located
    mapper = make_mapper(ds, cf.copy(), phases, str(tmp_path / (DSNAME + "_xmap.h5")))
    print(mapper)
    mapper.label_phase(parallelize=True)
    parallel, mapper.res = mapper.res, {}
    mapper.label_phase(parallelize=False)
    assert parallel.keys() == mapper.res.keys()
    for px, res in mapper.res.items():
        assert parallel[px][:4] == res[:4]
        np.testing.assert_array_equal(parallel[px][4], res[4])
    mapper.results_to_xmap()
    mapper.get_stats_raw_masks()
    mapper.get_stats_labeled_peaks()
    mapper.plot_ds_histogram(0, 1.0, 0.001)
    mapper.plot_tth_histogram(2, 16, 0.01)
    for colors in (None, "from_mask", "from_phase_ids"):
        mapper.plot_tth_eta(2, 16, phase_colors=colors)


def test_saved_outputs(mapped):
    ds = ImageD11.sinograms.dataset.load(mapped)
    cf = ImageD11.columnfile.columnfile(ds.col2dfile)
    assert "phase_ids" in cf.titles
    assert not set(PHASES + ["overlap", "assigned"]) & set(cf.titles)
    xmap = pixelmap.load_from_hdf5(mapped.replace("_dataset.h5", "_xmap.h5"))
    assert xmap.phases.pnames == ["notIndexed"] + PHASES
    for col in ("phase_ids", "Npks", "phase_map_completeness", "phase_map_uniqueness", "phase_label_confidence"):
        assert len(xmap.get(col)) == xmap.grid.nx * xmap.grid.ny
    assert set(np.unique(cf.phase_ids)) <= set(np.unique(xmap.phase_ids))
