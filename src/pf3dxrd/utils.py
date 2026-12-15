import os, sys, h5py
import numpy as np
import matplotlib.pyplot as pl

import fast_histogram

from ImageD11 import columnfile, refinegrains


""" general functions, mostly to work on ImageD11 columnfiles."""

# columnfile conversion: to/from dict export to hdf5, etc.. Mostly customized functions derived from ImageD11.columnfile.py
########################################################################################

def colf_to_hdf( colfile, hdffile, save_mode='minimal', name=None, compression='lzf', compression_opts=None):
    
        """
        Saves columnfile to hdf5. Updated from ImageD11.columnfile.colfile_to_hdf to make sure new data columns introduced in
        different modules of pf3dxrd are saved properly.
        
        Args:
        ---------
        colfile : columnfile
        hdffile : hdf5 file path name
        save mode : minimal / full. 
        Minimal mode saves only necessary information that cannot be computed with updateGeometry() (default),
        while full mode saves all columns 
        """  
        # LIST OF COLUMNS TO SAVE AS INTEGERS / FLOATS. UPDATED FROM IMAGED11
        INTS   = columnfile.INTS + ['xyi']              # store as np.int32 : max ~ 2.14e9
        LONGINTS = ['fp_id', 'omega_pair_id', 'eta_pair_id']        # store as np.int64 : max ~ 9.22e18
        SHORTINTS = ['h','k','l','xi','yi','phase_ids', 'grain_ids']  # store as np.int16 : max = 32768
        FLOATS = columnfile.FLOATS + ['sx', 'sy', 'fp_dist', 'r_dist', 'norm_intensity'] # store as np.float64
    
    
        if isinstance(colfile, columnfile.columnfile):
            c = colfile
        else:
            c = columnfile.columnfile( colfile )

        h = h5py.File( hdffile , 'w') # will overwrite if exists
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
        
        # col to exclude in "minimal" saving mode (can be recomputed with info from other columns, but takes a bit longer) 
        exclude = ['xl', 'yl', 'zl', 'tth', 'tthc', 'eta', 'gx', 'gy', 'gz', 'ds', 'dsc', 'sx', 'sy', 'r_dist', 'xi', 'yi']
        if save_mode == 'minimal':
            cols = [col for col in c.titles if col not in exclude]
        else:
            cols = c.titles
        
        for t in cols:
            if t in INTS:
                if t in SHORTINTS:
                    ty = np.int16
                elif t in LONGINTS:
                    ty = np.int64
                else:
                    ty = np.int32
            else:
                ty = np.float64
            # print "adding",t,ty
            dat = getattr(c, t).astype( ty )
            if t in list(g.keys()):
                if g[t].shape != dat.shape:
                    g[t].resize( dat.shape )
                g[t][:] = dat
            else:
                g.create_dataset( t, data = dat,
                                  compression=compression,
                                  compression_opts=compression_opts )
        if opened:
            h.close()
            


# Distortion corrections 
########################################################################################
# unit cell parameters, hkl rings etc.
########################################################################################
def update_colf_cell(cf, cell, spg, lattice_type, mute=False):
    """ update cf.parameters with new cell parameters and crystal symmetry (a, b, c, alpha, beta, gamma, sg, lattice) """
    uc = cell
    pars = [uc[0], uc[1], uc[2], uc[3], uc[4], uc[5], spg, lattice_type]
    parnames = 'cell__a', 'cell__b', 'cell__c', 'cell_alpha', 'cell_beta', 'cell_gamma', 'cell_sg', 'cell_lattice_[P,A,B,C,I,F,R]'

    for p, n in zip(pars, parnames):
        cf.parameters.parameters[n] = p
    if not mute:
        print('updated colfile parameters')
        
# Operations on columnfiles: drop column, merge two columnfiles, get columnfile size, etc.
########################################################################################
def get_colf_size(cf, disp=True):
    """ returns memory taken by the columnfile when loaded"""
    size_MB = sum([sys.getsizeof(cf[item]) for item in cf.keys()]) / (1024**2)
    if disp:
        print('Total size = ', '%.2f' %size_MB, 'MB')
    else:
        return size_MB
    
def select_subset_area(cf, selection_type = 'rectangle',
                  xmin=0, ymin=0, xmax=1, ymax=1,
                  xcenter=0, ycenter=0, r=1):
    """
    select subset of peaks based on (sx,sy) position in the sample. Peakfile must contain (sx,sy) coordinates
    Args:
    --------
    cf : columnfile
    selection_type : either 'rectangle' or 'circle'
    xmin, ymin, xmax, ymax : rectangle vertices for rectangle selection
    xcenter, ycenter, r : center coords and radius for circle selection
    
    Returns:
    ---------
    mask : peak selection as a Boolean mask
    """
    assert selection_type in ['rectangle', 'circle']
    
    if selection_type == 'rectangle':
        assert all([xmin < xmax, ymin < ymax])
        mask = np.all([cf.sx <= xmax, cf.sx >= xmin, cf.sy <= ymax, cf.sy >= ymin], axis=0) 
    else:
        mask = (cf.sx - xcenter)**2 + (cf.sy - ycenter)**2 <= r**2

    return mask


def select_tth_rings_fast(cf, tth_calc, tthcol='tth', tth_tol=0.02, tth_max=20):
    """ select all peaks within tth_tol distance from a list of hkl rings. useful to select a specific phase from computed hkl rings positions.
    
    Args:
    ----------
    cf: columnfile
    tthcol : two-theta column name. default is 'tth'
    tth_calc: array of calculated tth position for hkl rings
    tth_tol: tolerance in tth to select peaks around hkl rings
    tth_max: max tth cutoff
    
    Returns:
    ----------
    mhkl : peak selection as a Boolean mask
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


def compute_histogram(cf, datacol='tth', minval=0, maxval=20, step_size = 0.001, mask=None,
                          weight_by_intensity = True, doplot=False, density=False, **kwargs):
    """
    compute histogram of two-theta, d*, or anything else, over the selected range, weighted by intensity
    cf : columnfile
    ds : dataset file
    minval, maxval: range over which histogram is computed
    step_size : bin width
    mask: selection mask for data in histogram. default is None
    datacol (str) : column name.
    uself (bool)   : use 
    density : use density for histogram
    kwargs: kwargs to pass for plotting
    
    Return:
    histogram, bincens, binedges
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
        lf = refinegrains.lf(data_sel, cf.eta[msk])
        weights *= lf
    else:
        weights = np.ones(cf.nrows, dtype=float)
        
    hist, binedges = np.histogram(data_sel, weights=weights, bins=np.arange(minval, maxval, step_size), density=density)
    bincens = binedges[1:] - step_size / 2
    
    if doplot:
        fig = pl.figure(figsize=(10,5))
        pl.plot(bincens, hist, **kwargs)
        pl.xlabel(datacol)
             
    return hist, bincens, binedges


# Image reconstruction: do filtered back projection or use friedel pairs to reconstruct a 2D image of the sample
########################################################################################
def friedel_recon(cf, xbins, ybins, doplot=True, mask=None, weight_by_intensity=True, norm=False, **kwargs):
    """
    Image reconstruction Friedel pair position density
    Args:
    --------
    cf    : imageD11 columnfile with friedel pairs labeled
    mask  :  boolean array of length cf.nrows to filter data (default = None)
    plot  : choose whether to plot the data (True) or just return the output as a 2D array without plotting (False)
    weights_by_intensity : weights peak peaks by intensity in the 2D-histogram. Intensity defined as log(e+sumI). default is True
    norm : normalize reconstruction and sinogram. Default is False
    **kwargs : keyword arguments passed to matplotlib 
    
    Returns:
    r : Image reconstruction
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
                                      bins = (len(xbins), len(ybins)) );
    if norm is True:
        r = r / r.max()
    
    if doplot is True:
        f = pl.figure(figsize=(5,5))
        ax = f.add_subplot(111)
        ax.pcolormesh(xbins, ybins, r, **kwargs);
        ax.set_ylabel('y mm')
        ax.set_xlabel('x mm')
        ax.set_title('Friedel pairs reconstruction')
        return f,r
    else:
        return r



def random_color_map(ncolors):
    """ return random color map with specified number of colors. Useful for plotting phase or grain id maps"""
    colors = np.concatenate( (np.array([[0,0,0]]), np.random.rand(ncolors,3) ), axis=0)  
    cmap = pl.matplotlib.colors.ListedColormap(colors)
    return cmap

