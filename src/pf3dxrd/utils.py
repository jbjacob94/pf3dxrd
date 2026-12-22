"""
General helpers, mostly for ImageD11 columnfiles (peakfiles).

Saving to hdf5, detector distortion, unit cell and hkl rings, peak
selection (subsets, two-theta rings, sample area), histograms, sinogram and
Friedel pair image reconstruction.
"""

import os, sys, h5py, tqdm
import numpy as np
import matplotlib.pyplot as pl
import gc
import signal, threading, contextlib

import fast_histogram
import skimage.transform

from ImageD11 import unitcell, blobcorrector, columnfile, refinegrains, friedel_pairs
from ImageD11.sinograms import geometry, roi_iradon



# columnfile conversion: to/from dict export to hdf5, etc.. Mostly customized functions derived from ImageD11.columnfile.py
########################################################################################

# LIST OF COLUMNS TO SAVE AS INTEGERS / FLOATS. UPDATED FROM IMAGED11
# explicit dtypes keep large columnfiles small on disk and in memory
HDF_INTS = columnfile.INTS + ['xyi', 'grain_ids']             # store as np.int32 : max ~ 2.14e9
HDF_LONGINTS = ['fp_id', 'quadruplet_id']                    # store as np.int64 : max ~ 9.22e18 (+ every column ending in 'pair_id')
HDF_SHORTINTS = ['h','k','l','xi','yi','phase_ids']          # store as np.int16 : max = 32767
# col to exclude in "minimal" saving mode (can be recomputed with info from other columns, but takes a bit longer)
HDF_MINIMAL_EXCLUDE = ['xl', 'yl', 'zl', 'tth', 'tthc', 'eta', 'gx', 'gy', 'gz', 'ds', 'dsc', 'sx', 'sy', 'r_dist', 'xi', 'yi',
                       'norm_intensity']   # norm_intensity: computed on the fly, see lorentz_intensity


def hdf_dtype(colname):
    """dtype used by colf_to_hdf for a column."""
    if colname in HDF_SHORTINTS:
        return np.int16
    if colname in HDF_LONGINTS or colname.endswith('pair_id'):
        return np.int64
    if colname in HDF_INTS:
        return np.int32
    return np.float64


def _peaks_group(h, name=None):
    """hdf5 group of a peakfile: `name`, or the first group."""
    if name is None:
        name = list(h.keys())[0]
    return h[name]


def colf_to_hdf( colfile, hdffile, save_mode='minimal', name=None, compression='lzf', compression_opts=None,
                 rows=None, exclude=None, append=False):
    
        """
        Save a columnfile to hdf5.

        Adapted from ImageD11.columnfile.colfile_to_hdf so that the columns added by
        pf3dxrd are saved with a suitable dtype. Columns are written one at a time:
        no copy of the whole table is made.

        Parameters
        ----------
        colfile : ImageD11.columnfile.columnfile or str
            Columnfile, or a file it can be loaded from.
        hdffile : str
            Output file (overwritten if it exists). Written to a temporary file
            first, then renamed, so the input file can be overwritten safely.
        save_mode : {'minimal', 'full'}
            'minimal' skips columns that updateGeometry can recompute (xl, tth, eta,
            g-vectors, ds, sx, sy, xi, yi, ...); 'full' saves all columns.
        name : str, optional
            hdf5 group name. Default: the columnfile name, or 'peaks'.
        compression, compression_opts :
            Passed to h5py create_dataset.
        rows : bool mask or index array, optional
            Save only these rows (selected column by column).
        exclude : list of str, optional
            Columns not saved.
        append : bool
            Append the rows to an existing file written by colf_to_hdf (same
            columns: the columns of the file must be in colfile; other columns of
            colfile are ignored). The file is changed in place.
        """
        if isinstance(colfile, columnfile.columnfile):
            c = colfile
        else:
            c = columnfile.columnfile( colfile )

        def coldata(t):
            dat = getattr(c, t)
            if rows is not None:
                dat = dat[rows]
            return dat.astype( hdf_dtype(t) )

        if append:
            with h5py.File(hdffile, 'a') as h:
                g = _peaks_group(h, name)
                missing = [t for t in g.keys() if t not in c.titles]
                assert not missing, f'columns {missing} of {hdffile} are not in the columnfile'
                for t in list(g.keys()):
                    dat = coldata(t)
                    n0 = g[t].shape[0]
                    g[t].resize((n0 + len(dat),))
                    g[t][n0:] = dat
            return

        tmpfile = hdffile + '.tmp'
        h = h5py.File( tmpfile , 'w')
        opened = True
        
        if name is None:
            # Take the file name
            try:
                name = os.path.split(c.filename)[-1]
            except:
                name = 'peaks'
        if name in list(h.keys()):
            g = h[name]
        else:
            g = h.create_group( name )
        g.attrs['ImageD11_type'] = 'peaks'
        
        excl = list(exclude) if exclude is not None else []
        if save_mode == 'minimal':
            excl += HDF_MINIMAL_EXCLUDE
        cols = [col for col in c.titles if col not in excl]
        
        for t in cols:
            dat = coldata(t)
            g.create_dataset( t, data = dat, maxshape = (None,),   # resizable: rows can be appended
                              compression=compression,
                              compression_opts=compression_opts )
            del dat
        if opened:
            h.close()
        os.replace(tmpfile, hdffile)   # overwrite only once the file is complete


def add_column_to_hdf(hdffile, colname, values, rows=None, fill=-1, name=None):
    """
    Write one column into a peakfile saved with colf_to_hdf, in place (the other
    columns are not read: no need to load the peakfile).

    Parameters
    ----------
    hdffile : str
        Peakfile.
    colname : str
        Column name (replaced if it exists). dtype: see hdf_dtype.
    values : ndarray
        Column values: one per row of the file, or one per entry of rows.
    rows : index array or bool mask, optional
        Rows of the file to set; the others get `fill`.
    fill : scalar
        Value of the rows not in `rows`.
    name : str, optional
        hdf5 group. Default: the first group of the file.
    """
    with h5py.File(hdffile, 'a') as h:
        g = _peaks_group(h, name)
        nrows = g[list(g.keys())[0]].shape[0]
        if rows is None:
            col = np.asarray(values).astype(hdf_dtype(colname))
        else:
            col = np.full(nrows, fill, dtype=hdf_dtype(colname))
            col[rows] = values
        assert len(col) == nrows, f'{len(col)} values for {nrows} rows'
        if colname in g:
            del g[colname]
        g.create_dataset(colname, data=col, maxshape=(None,), compression='lzf')


def hdf_copy_rows(src, dst, rows, name=None, compression='lzf'):
    """
    Copy rows of a peakfile to another hdf5 file, column by column (the peakfile
    is not loaded). If dst exists, the rows are appended to it (its columns
    must be in src).

    Parameters
    ----------
    src, dst : str
        Source and destination hdf5 files.
    rows : bool mask or index array
        Rows of src to copy.
    name : str, optional
        hdf5 group of src. Default: the first group.
    """
    with h5py.File(src, 'r') as hs:
        gs = _peaks_group(hs, name)
        if os.path.exists(dst):
            with h5py.File(dst, 'a') as hd:
                gd = _peaks_group(hd)
                missing = [t for t in gd.keys() if t not in gs]
                assert not missing, f'columns {missing} of {dst} are not in {src}'
                for t in list(gd.keys()):
                    dat = gs[t][()][rows].astype(gd[t].dtype)
                    n0 = gd[t].shape[0]
                    gd[t].resize((n0 + len(dat),))
                    gd[t][n0:] = dat
        else:
            tmpfile = dst + '.tmp'
            with h5py.File(tmpfile, 'w') as hd:
                gd = hd.create_group(os.path.basename(dst))
                gd.attrs['ImageD11_type'] = 'peaks'
                for t in gs.keys():
                    dat = gs[t][()][rows].astype(hdf_dtype(t))
                    gd.create_dataset(t, data=dat, maxshape=(None,), compression=compression)
            os.replace(tmpfile, dst)


def load_peaks(ds, pksfile=None, parfile=None, update_geometry=True):
    """
    Load the peakfile of a dataset, with its parameters and geometry.

    Parameters
    ----------
    ds : ImageD11.sinograms.dataset.DataSet
        Dataset (parfile and y0 are read from it).
    pksfile : str, optional
        Peakfile. Default: ds.col2dfile (<dsname>_peaks_2d.h5).
    parfile : str, optional
        Parameter file. Default: ds.parfile.
    update_geometry : bool
        Compute tth, eta, g-vectors (and sx, sy) with
        friedel_pairs.update_geometry_fpairs if the peakfile has Friedel
        pairs, else with cf.updateGeometry().

    Returns
    -------
    cf : ImageD11.columnfile.columnfile
    """
    if pksfile is None:
        pksfile = ds.col2dfile
    cf = columnfile.columnfile(pksfile)
    cf.parameters.loadparameters(ds.parfile if parfile is None else parfile)
    if update_geometry:
        if any(t.endswith('_pair_id') for t in cf.titles):
            pair_type, _ = friedel_pairs.update_geometry_fpairs(cf, ds)
            print(f'{pksfile}: {cf.nrows} peaks, geometry from {pair_type} pairs, y0 = {ds.y0}')
        else:
            cf.updateGeometry()
            print(f'{pksfile}: {cf.nrows} peaks, no Friedel pairs')
    return cf


def save_peaks(cf, ds, pksfile=None, save_mode='minimal', rows=None, exclude=None, append=False):
    """
    Save a peakfile with colf_to_hdf (column by column, no copy of the table).

    Default file: ds.col2dfile (<dsname>_peaks_2d.h5). rows, exclude, append:
    see colf_to_hdf. Peaks removed from ds.col2dfile go to another file (e.g.
    <dsname>_peaks_2d_junk.h5) so that no peak is lost.
    """
    if pksfile is None:
        pksfile = ds.col2dfile
    colf_to_hdf(cf, pksfile, save_mode=save_mode, rows=rows, exclude=exclude, append=append)
    n = cf.nrows if rows is None else len(np.arange(cf.nrows)[rows])
    print(f'{n} peaks {"appended" if append else "saved"} to {pksfile}')
    return pksfile



# unit cell parameters, hkl rings etc.
########################################################################################
@contextlib.contextmanager
def timeout(seconds, exception=RuntimeError):
    """
    Raise `exception` if the block runs longer than `seconds` (replaces interruptingcow.timeout).

    Uses SIGALRM, so it only works in the main thread of a process on unix
    (also inside multiprocessing workers). Elsewhere the block runs without a limit.
    """
    if not hasattr(signal, 'setitimer') or threading.current_thread() is not threading.main_thread():
        yield
        return

    def _handler(signum, frame):
        raise exception(f'timed out after {seconds} s')

    old = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def lorentz_intensity(cf, rows=None):
    """
    Lorentz-corrected peak intensity, computed on the fly.

    sum_intensity * sin(2theta) * |sin(eta)|, the 3DXRD Lorentz factor (as
    ImageD11.refinegrains.lf). Not stored in the peakfile.

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
        Peakfile with sum_intensity, tth and eta.
    rows : array_like, optional
        Row indices or bool mask. Default: all rows.

    Returns
    -------
    ndarray
    """
    if rows is None:
        rows = slice(None)
    return (cf.sum_intensity[rows] * np.sin(np.radians(cf.tth[rows]))
            * np.abs(np.sin(np.radians(cf.eta[rows]))))


def get_uc(cf):
    """
    Unit cell and hkl rings from the parameters of a columnfile.

    Returns
    -------
    uc : ImageD11.unitcell.unitcell
    ds : ndarray
        Unique d* of the rings.
    hkls : dict
        hkl of each ring (uc.ringhkls).
    tth_calc : list of float
        Two-theta of the rings (deg).
    wl : float
        Wavelength.
    """
    wl = cf.parameters.get('wavelength')
    spg = cf.parameters.get('cell_sg')
    # compute unit cell
    uc = unitcell.unitcell_from_parameters(cf.parameters)
    uc.makerings(cf.ds.max())
    ds = uc.ringds
    hkls = uc.ringhkls
    ds = np.unique(ds)
    tth_calc = [np.arcsin( wl*d/2 )*360/np.pi for d in ds]
    return uc, ds, hkls, tth_calc, wl

def gethkl(cell,spg, sym, wl, dsmax=1.):
    """Return unique d* and hkl rings up to dsmax for a cell, space group `spg` and symmetry `sym`."""
    u = unitcell.unitcell(cell,sym)
    hkls = u.gethkls_xfab(dsmax, spg) 
    d = [hkls[i][0] for i in range(len(hkls))]
    d = np.unique(d)
    return d, hkls

def update_colf_cell(cf, cell, spg, lattice_type, mute=False):
    """
    Set cell parameters, space group and lattice type in cf.parameters.

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
    cell : array_like
        [a, b, c, alpha, beta, gamma].
    spg : int
        Space group number.
    lattice_type : str
        Lattice letter (P, A, B, C, I, F, R).
    mute : bool
        Do not print.
    """
    uc = cell
    pars = [uc[0], uc[1], uc[2], uc[3], uc[4], uc[5], spg, lattice_type]
    parnames = 'cell__a', 'cell__b', 'cell__c', 'cell_alpha', 'cell_beta', 'cell_gamma', 'cell_sg', 'cell_lattice_[P,A,B,C,I,F,R]'

    for p, n in zip(pars, parnames):
        cf.parameters.parameters[n] = p
    if not mute:
        print('updated colfile parameters')
        
def get_Xray_energy(wl):
    """Return the X-ray energy (keV) for wavelength `wl` (Angstrom)."""
    E_kev = 6.62607015e-34*2.99792e8/(wl*1e-10) / 1.60218e-19 / 1e3
    return E_kev

# Operations on columnfiles: drop column, merge two columnfiles, get columnfile size, etc.
########################################################################################
def merge_peakfiles(cf_list):
    """Merge peakfiles with the same columns into one columnfile."""
    titles_all = [cf.titles for cf in cf_list]
    assert all([t == titles_all[0] for t in titles_all]), 'Cannot merge peakfiles with different columns' 
    
    big_cf_dict = {t:np.concatenate([cf.getcolumn(t) for cf in cf_list]) for t in titles_all[0]}
    cf_merged = columnfile.colfile_from_dict(big_cf_dict)
    return cf_merged
    
def dropcolumn(cf, colname):
    """Return a copy of columnfile cf without column `colname`."""
    assert colname in cf.titles
    titles = [t for t in cf.titles if t != colname]
    c_out = columnfile.newcolumnfile(titles=titles)
    c_out.setparameters(cf.parameters)
    c_out.set_bigarray( [ cf[t] for t in titles ] )
    del cf
    return c_out

def get_colf_size(cf, disp=True):
    """Memory used by a columnfile (MB). Printed if disp, else returned."""
    size_MB = sum([sys.getsizeof(cf[item]) for item in cf.keys()]) / (1024**2)
    if disp:
        print('Total size = ', '%.2f' %size_MB, 'MB')
    else:
        return size_MB
    
def select_subset(cf, rowinds=None, cols=None):
    """
    Subset of a peakfile: selected rows and columns.

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
        Peakfile.
    rowinds : ndarray, optional
        Row indices, or a bool mask of length cf.nrows. Default: all rows.
    cols : list of str, optional
        Columns to keep. Default: all.

    Returns
    -------
    ImageD11.columnfile.columnfile
        New columnfile with the parameters of cf.
    """
    pars = cf.parameters
    if cols is None:
        cols = cf.titles
     
    if rowinds is None:
        rowinds = np.full(cf.nrows, True)
        
    else:
        # conver row indices to bool array
        rowinds = np.asarray(rowinds)
        if rowinds.dtype != bool:
            assert rowinds.max() < cf.nrows, 'max row index exceeds total row number'
            arr = np.full(cf.nrows,False)
            arr[rowinds] = True
            rowinds = arr
    
    assert all([c in cf.titles for c in cols]), 'column names not recognized'
    
    cf_sub = columnfile.colfile_from_dict({t:cf.getcolumn(t)[rowinds] for t in cols})
    cf_sub.setparameters(pars)
    # Run garbage collection
    gc.collect()  
    return cf_sub    

def select_subset_area(cf, selection_type = 'rectangle',
                  xmin=0, ymin=0, xmax=1, ymax=1,
                  xcenter=0, ycenter=0, r=1):
    """
    Select peaks by their (sx, sy) position in the sample.

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
        Peakfile with sx, sy.
    selection_type : {'rectangle', 'circle'}
        Shape of the area.
    xmin, ymin, xmax, ymax : float
        Rectangle bounds.
    xcenter, ycenter, r : float
        Circle centre and radius.

    Returns
    -------
    mask : ndarray of bool
    """
    assert selection_type in ['rectangle', 'circle']
    
    if selection_type == 'rectangle':
        assert all([xmin < xmax, ymin < ymax])
        mask = np.all([cf.sx <= xmax, cf.sx >= xmin, cf.sy <= ymax, cf.sy >= ymin], axis=0) 
    else:
        mask = (cf.sx - xcenter)**2 + (cf.sy - ycenter)**2 <= r**2

    return mask


def recast(ary):
    """Repeat each element twice: [x1, x2, ..., xn] -> [x1, x1, x2, x2, ..., xn, xn]. Useful for Friedel pair labels."""
    return np.concatenate((ary,ary)).reshape((2,len(ary))).T.reshape((2*len(ary)))     


def select_tth_rings(cf, tth_calc, tth_tol, tth_max=20, is_sorted=False):
    """
    Select peaks within tth_tol of a list of hkl ring positions.

    Sorts cf by two-theta (tthc if present, else tth). select_tth_rings_fast
    does the same without sorting cf.

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
        Peakfile.
    tth_calc : array_like
        Two-theta of the hkl rings.
    tth_tol : float
        Two-theta tolerance.
    tth_max : float
        Rings above this two-theta are ignored.
    is_sorted : bool
        cf is already sorted by two-theta.

    Returns
    -------
    mask : ndarray of bool
    """
    # use tth or tthc. Arrays need to be sorted on tth/tthc for indices selection
    if 'tthc' in cf.titles:
        if not is_sorted or cf.sortedby != 'tth':
            cf.sortby('tthc')
        tth = cf.tthc
    else:
        if not is_sorted or cf.sortedby != 'tth':
            cf.sortby('tth')
        tth = cf.tth

    # initialize indices
    inds = []
    tth_max = min(tth_max, max(tth))
    # scan each tth ring and select peaks
    
    for hkl in tth_calc:
        if hkl >= tth_max:
            break
        imin, imax = np.searchsorted(tth, hkl - tth_tol), np.searchsorted( tth, hkl + tth_tol)
        inds.extend(np.r_[imin:imax])
    inds = np.asarray(inds)

    # transform indices to a bool array of len cf.nrows
    mhkl = np.zeros(cf.nrows, dtype=bool)
    mhkl[inds] = True

    return mhkl


def select_tth_rings_fast(cf, tth_calc, tthcol='tth', tth_tol=0.02, tth_max=20):
    """
    Select peaks within tth_tol of a list of hkl ring positions.

    Does not reorder cf.

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
        Peakfile.
    tth_calc : array_like
        Two-theta of the hkl rings.
    tthcol : str
        Two-theta column.
    tth_tol : float
        Two-theta tolerance.
    tth_max : float
        Rings above this two-theta are ignored.

    Returns
    -------
    mask : ndarray of bool
        In the row order of cf.
    """
    
    # select tth col (old code uses 'tthc' for corrected two-theta, deprecated)
    assert tthcol in cf.titles, 'tth column name not recognized'
    tth = cf.getcolumn(tthcol).copy()

    # work on ordered tth array: define forward and reverse mapping relative to columnfile order
    order = np.argsort(tth)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    tth_sorted = tth[order]
    
    # initialize indices
    inds = []
    tth_max = min(tth_max, max(tth))
    # scan each tth ring and select peaks
    
    for tth0 in sorted(tth_calc):
        if tth0 >= tth_max:
            break
        imin, imax = np.searchsorted(tth_sorted, tth0 - tth_tol), np.searchsorted( tth_sorted, tth0 + tth_tol)
        inds.extend(np.r_[imin:imax])
    inds = np.asarray(inds)

    # transform indices to a bool array of len cf.nrows
    mhkl_ordered = np.zeros(cf.nrows, dtype=bool)
    mhkl_ordered[inds] = True

    # reorder mask to match with columnfile ordering
    mhkl = mhkl_ordered[inv_order]

    return mhkl


def compute_tth_histogram(cf, tthcol='tth', tthmin=0, tthmax=20, tthstep = 0.001, mask=None,
                          uself=True, doplot=False, density=False, **kwargs):
    """
    Intensity-weighted two-theta histogram.

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
        Peakfile.
    tthcol : str
        Two-theta column.
    tthmin, tthmax : float
        Two-theta range.
    tthstep : float
        Bin width.
    mask : ndarray of bool, optional
        Peak selection.
    uself : bool
        Apply the Lorentz factor L = sin(2 theta) |sin(eta)| (Poulsen 2004) to
        the intensity weights.
    doplot : bool
        Plot the histogram.
    density : bool
        Passed to np.histogram.
    **kwargs
        Passed to plot.

    Returns
    -------
    hist, bincens, binedges : ndarray
    """
    if mask is None:
        m = np.full(cf.nrows, True)
    else:
        m = mask
    
    # select tth col + range
    tth = cf.getcolumn(tthcol)
    msk = np.all([tth <= tthmax, tth >= tthmin, m], axis=0)
    tth_sel = tth[msk]
    
    #Lorentz factor for intensity correction
    if uself:
        weights = cf.sum_intensity[msk] * (np.exp( cf.ds[msk]*cf.ds[msk]*0.2 ) )
        lf = refinegrains.lf(tth_sel, cf.eta[msk])
        weights *= lf
    else:
        weights = cf.sum_intensity[msk]
        
    hist, binedges = np.histogram(tth_sel, weights=weights, bins=np.arange(tthmin, tthmax, tthstep), density=density)
    bincens = binedges[1:] - tthstep / 2
    
    if doplot:
        fig = pl.figure(figsize=(10,5))
        pl.plot(bincens, hist, **kwargs)
        pl.xlabel('two-thet deg')
             
    return hist, bincens, binedges


def compute_histogram(cf, datacol='tth', minval=0, maxval=20, step_size = 0.001, mask=None,
                          weight_by_intensity = True, doplot=False, density=False, **kwargs):
    """
    Intensity-weighted histogram of a peakfile column (two-theta, d*, ...).

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
        Peakfile.
    datacol : str
        Column.
    minval, maxval : float
        Range.
    step_size : float
        Bin width.
    mask : ndarray of bool, optional
        Peak selection.
    weight_by_intensity : bool
        Weight by intensity, with the Lorentz factor
        L = sin(2 theta) |sin(eta)| (Poulsen 2004).
    doplot : bool
        Plot the histogram.
    density : bool
        Passed to np.histogram.
    **kwargs
        Passed to plot.

    Returns
    -------
    hist, bincens, binedges : ndarray
    """
    if mask is None:
        m = np.full(cf.nrows, True)
    else:
        m = mask
    
    # select tth col + range
    data = cf.getcolumn(datacol)
    msk = np.all([data <= maxval, data >= minval, m], axis=0)
    data_sel = data[msk]
    
    #Lorentz factor for intensity correction:  L( theta,eta ) = sin( 2*theta )*|sin( eta )| (Poulsen 2004) 
    if weight_by_intensity:
        weights = cf.sum_intensity[msk] * (np.exp( cf.ds[msk]*cf.ds[msk]*0.2 ) )
        lf = refinegrains.lf(cf.tth[msk], cf.eta[msk])   # Lorentz factor from two-theta, whatever datacol is
        weights *= lf
    else:
        weights = np.ones(len(data_sel), dtype=float)
        
    hist, binedges = np.histogram(data_sel, weights=weights, bins=np.arange(minval, maxval, step_size), density=density)
    bincens = binedges[1:] - step_size / 2
    
    if doplot:
        fig = pl.figure(figsize=(10,5))
        pl.plot(bincens, hist, **kwargs)
        pl.xlabel(datacol)
             
    return hist, bincens, binedges


def split_xy_chunks(cf,ds, nx, ny, doplot=True):
    """
    Split a peakfile into rectangular chunks of the sample from (sx, sy).

    Adds a chunk_id column to cf.

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
        Peakfile with sx, sy.
    ds : ImageD11.sinograms.dataset.DataSet
        Dataset (gives ybinedges).
    nx, ny : int
        Number of chunks along x and y.
    doplot : bool
        Plot the chunk grid over the Friedel pair reconstruction.

    Returns
    -------
    chunks : dict
        {chunk_id: [(xmin, xmax, ymin, ymax)]}.
    """
    # bins for chunking
    xbins = np.linspace(ds.ybinedges.min(), ds.ybinedges.max(), nx+1)
    ybins = np.linspace(ds.ybinedges.min(), ds.ybinedges.max(), ny+1)
    
    cf.setcolumn(np.full(cf.nrows, -1, dtype=np.int32), 'chunk_id')   # no fp_id column with the new ImageD11 pairing
    chunk_labels = np.arange(nx*ny)
    
    # chunk splitting
    chunks = {}
    for chk in tqdm.tqdm(chunk_labels):
        row = chk // nx
        col = chk % nx
        
        # x-y coords of chunk. return them as a dict
        xmin, xmax, ymin, ymax = xbins[col], xbins[col+1], ybins[row], ybins[row+1]
        chunks[chk] = [( xmin, xmax, ymin, ymax )]

        msk = select_subset_area(cf, 'rectangle', xmin, ymin, xmax, ymax)
        cf.chunk_id[msk] = chk
    
    if doplot:
        fpr = friedel_recon(cf, ds.ybinedges, ds.ybinedges,doplot=False, mask=None, weight_by_intensity=True, norm=True)
        pl.figure()
        pl.pcolormesh(ds.ybinedges, ds.ybinedges,fpr.T, cmap='Greys_r')
        pl.hlines(y = ybins[1:-1], xmin = min(xbins), xmax = max(xbins), colors='red', alpha=.8)
        pl.vlines(x = xbins[1:-1], ymin = min(ybins), ymax = max(ybins), colors='red', alpha=.8)
        pl.xlabel('x (dty units)')
        pl.ylabel('y (dty units)')
    return chunks

    
    
# Image reconstruction: do filtered back projection or use friedel pairs to reconstruct a 2D image of the sample
########################################################################################
def iradon_recon(cf, ds, mask=None, y0=None, weight_by_intensity=True,
                 norm_per_angle=True, norm=False, half_scan=None, pad=None,
                 filter_name='hamming', workers=1, doplot=True, **kwargs):
    """
    Compute a sinogram from peaks and reconstruct it by filtered back-projection,
    with the rotation axis at y0.

    Args:
    ---------
    cf    : ImageD11 columnfile with omega, dty and sum_intensity
    ds    : ImageD11.sinograms.dataset.DataSet. Its bins (ds.obinedges,
            ds.ybinedges) are used for the sinogram (via ds.sinohist).
    mask  : boolean array of length cf.nrows to filter peaks (default: all)
    y0    : dty of the rotation axis. Default: ds.y0, else ds.guess_y0()
            (centre of the scanned range, only right for symmetric scans).
    weight_by_intensity : weight peaks by log(e + sum_intensity) (default True).
            Otherwise each peak counts 1.
    norm_per_angle : divide each projection (omega column) by its maximum
            (default True, as before).
    norm  : scale the reconstruction to its 99.95th percentile, clipped to 1.
    half_scan : apply the half-scan weighting (axis row x0.5, unmeasured side x0).
            Default None: True if ds.ybin_real_mask exists and holds padded bins
            (i.e. ds.correct_bins_for_half_scan was called).
    pad   : extra pixels added to the reconstruction size. Default: the minimum
            from geometry.sino_shift_and_pad so the whole scanned range fits.
    filter_name : FBP filter ('ramp', 'shepp-logan', 'cosine', 'hamming', 'hann')
    workers : threads for the back-projection
    doplot : plot sinogram and reconstruction
    **kwargs : passed to matplotlib imshow

    Returns:
    ---------
    sino  : (ny, nomega) sinogram, dty along axis 0 (rows = ds.ybincens)
    recon : (N, N) reconstruction, pixel size ds.ystep. The rotation axis is on
            pixel (N//2, N//2): recon[i, j] is at sx = (i - N//2) * ystep,
            sy = -(j - N//2) * ystep (ImageD11 "reconstruction space", see
            ImageD11.sinograms.geometry). Plot with origin='lower'.
    """
    if mask is None:
        mask = np.ones(cf.nrows, dtype=bool)
    if y0 is None:
        if getattr(ds, 'y0', None) is None:
            ds.guess_y0()
            print('iradon_recon: ds.y0 not set, using centre of scan y0 =', ds.y0)
        y0 = ds.y0

    if weight_by_intensity:
        weights = np.log(np.exp(1) + cf.sum_intensity[mask])
    else:
        weights = np.ones(mask.sum())

    # sinohist bins on (omega, dty) -> transpose to (dty, omega) for iradon
    sino = ds.sinohist(weights=weights, omega=cf.omega[mask],
                       dty=cf.dty[mask]).T.astype(float)

    if norm_per_angle:
        colmax = sino.max(axis=0)
        sino = np.where(colmax > 0, sino / np.where(colmax > 0, colmax, 1), 0.)

    # shift that moves the rotation axis (y0) onto row ny//2, as expected by iradon
    ny = sino.shape[0]
    ymin = ds.ybincens[0]
    shift, minpad = geometry.sino_shift_and_pad(y0, ny, ymin, ds.ystep)
    if pad is None:
        pad = int(minpad)

    if half_scan is None:
        real = getattr(ds, 'ybin_real_mask', None)
        half_scan = real is not None and not np.all(real)
    sino_to_recon = sino
    if half_scan:
        sino_to_recon = roi_iradon.apply_halfmask_to_sino(
            sino, axis_row=ny // 2 - shift,
            real_mask=getattr(ds, 'ybin_real_mask', None))

    recon = roi_iradon.run_iradon(sino_to_recon, ds.obincens, pad=pad,
                                  shift=shift, workers=workers,
                                  filter_name=filter_name)

    if norm:
        rmax = np.percentile(recon, 99.95)
        recon = np.where(recon <= rmax, recon / rmax, 1.)

    print('y0 = {:.4f}, shift = {:.3f} px, sino {}, recon {}'.format(
        y0, shift, sino.shape, recon.shape))

    if doplot:
        import matplotlib.pyplot as pl
        n = recon.shape[0]
        lo = (-(n // 2) - 0.5) * ds.ystep
        hi = (n - n // 2 - 0.5) * ds.ystep
        f, a = pl.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
        a[0].imshow(sino, aspect='auto', origin='lower', interpolation='nearest',
                    extent=(ds.obinedges[0], ds.obinedges[-1],
                            ds.ybinedges[0], ds.ybinedges[-1]), **kwargs)
        a[0].axhline(y0, color='r', lw=0.8, ls='--')
        a[0].set_xlabel('omega')
        a[0].set_ylabel('dty')
        a[0].set_title('sinogram (red: y0)')
        # rows = sx, columns = -sy (reconstruction space)
        a[1].imshow(recon, origin='lower', extent=(-lo, -hi, lo, hi), **kwargs)
        a[1].plot(0, 0, 'r+')
        a[1].set_xlabel('sy (axis reversed)')
        a[1].set_ylabel('sx')
        a[1].set_title('iradon reconstruction (+: rotation axis)')
    else:
        f = None
    return f, sino, recon



def friedel_recon(cf, xbins, ybins, doplot=True, mask=None, weight_by_intensity=True, norm=False, unit='dty units', **kwargs):
    """
    Image of the sample from Friedel pair positions: 2D histogram of (sx, sy).

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
        Peakfile with sx, sy.
    xbins, ybins : ndarray
        Bin edges.
    doplot : bool
        Plot the image.
    mask : ndarray of bool, optional
        Peak selection.
    weight_by_intensity : bool
        Weight peaks by log(e + sum_intensity).
    norm : bool
        Normalise to max 1.
    unit : str
        Unit of sx, sy for the axis labels, e.g. ImageD11.friedel_pairs.dty_unit_name(dty_unit).
    **kwargs
        Passed to pcolormesh.

    Returns
    -------
    r : ndarray
        Image, shape (len(xbins)-1, len(ybins)-1), indexed r[x, y]. Returned as (fig, r) if doplot.
    """
    if mask is None :
        mask=np.full(cf.nrows,True)
        
    if weight_by_intensity is True:
        weights = np.log(np.exp(1)+cf.sum_intensity[mask])
    else:
        weights = np.ones(cf.sum_intensity[mask].shape)
        
    r = fast_histogram.histogram2d(   cf.sx[mask], 
                                      cf.sy[mask],
                                      weights = weights,   # gives more weight to peaks with high intensity
                                      range = [[xbins[0], xbins[-1]],
                                               [ybins[0], ybins[-1]]],
                                      bins = (len(xbins)-1, len(ybins)-1) );   # r[x, y], one bin per pair of edges
    if norm is True:
        r = r / r.max()
    
    if doplot is True:
        f = pl.figure(figsize=(5,5))
        ax = f.add_subplot(111)
        ax.pcolormesh(xbins, ybins, r.T, **kwargs);   # sx right, sy up (as Pixelmap.plot and TensorMap.plot)
        ax.set_aspect(1)
        ax.set_xlabel(f'sx ({unit})')
        ax.set_ylabel(f'sy ({unit})')
        ax.set_title('Friedel pairs reconstruction')
        return f,r
    else:
        return r



def random_color_map(ncolors):
    """Colour map with black then `ncolors` random colours, for phase or grain id maps."""
    colors = np.concatenate( (np.array([[0,0,0]]), np.random.rand(ncolors,3) ), axis=0)  
    cmap = pl.matplotlib.colors.ListedColormap(colors)
    return cmap

