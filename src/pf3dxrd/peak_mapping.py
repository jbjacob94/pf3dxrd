"""
Mapping between peaks in a peakfile and pixels / grains of a pixel map.

Each peak gets pixel labels (xi, yi, xyi) from its (sx, sy) position in the
sample. With the peakfile sorted by xyi, the peaks of a pixel, a kernel of
pixels or a grain mask are found with np.searchsorted.
"""

import warnings

import numpy as np
from tqdm import tqdm








# Peak mapping on a 2D pixel grid and peak selection by pixel index
###########################################################################

def xyi(xi, yi):
    """
    Unique pixel index xyi = xi + 10000 * yi, as used in pixelmap.

    Valid for maps less than 10000 pixels wide.
    """
    return int(xi+10000*yi)


def xyi_inv(xyi):
    """Pixel coordinates (xi, yi) of pixel index xyi (inverse of xyi)."""
    xi = xyi % 10000
    yi = xyi // 10000
    return xi, yi


def add_pixel_labels(cf, ds, y0=None):
    """
    Add pixel labels xi, yi and xyi to each peak, from its (sx, sy) position.

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
        Peakfile with sx, sy columns (peak positions in the sample frame).
    ds : ImageD11.sinograms.dataset.DataSet
        Dataset, gives the bins (ybinedges, ystep).
    y0 : float, optional
        Position of the rotation axis in dty. Default: ds.y0 (fitted value), or
        the centre of the dty range with a warning if ds has no y0.

    Notes
    -----
    Adds columns xi, yi and xyi to cf. See also xyi. Peaks with NaN sx or sy
    (not located) get xi = yi = xyi = -1.
    """
    assert all(['sx' in cf.titles, 'sy' in cf.titles]), '(sx,sy) coordinates in sample reference frame have not been computed'
    if y0 is None:
        y0 = getattr(ds, 'y0', None)
    if y0 is None:
        y0 = 0.5 * (ds.ymax + ds.ymin)
        warnings.warn(f'no y0 given and none in ds: using the centre of the dty range, y0 = {y0}. This is likely wrong: fit y0 first')
    # xi, yi: pixel coord label for each peak. Peaks with NaN sx / sy -> -1
    # NOTE: round() gives the index of the nearest bin *edge* (pixel centres on
    # ybinedges, one pixel per edge, see pixelmap.create_from_dataset). Kept as is
    # for backward consistency with existing pixel maps.
    located = np.isfinite(cf.sx) & np.isfinite(cf.sy)
    xi = np.full(cf.nrows, -1, dtype=np.int32)
    yi = np.full(cf.nrows, -1, dtype=np.int32)
    xi[located] = np.round(((cf.sx[located] + y0 - ds.ybinedges[0])/ds.ystep)).astype(np.int32)
    yi[located] = np.round(((cf.sy[located] + y0 - ds.ybinedges[0])/ds.ystep)).astype(np.int32)

    cf.addcolumn( xi, 'xi' )
    cf.addcolumn( yi, 'yi')
    xyi = np.where(located, xi + yi * 10000, -1)
    cf.addcolumn( xyi.astype(int), 'xyi')   # do not use np.uint32, for some reasons it is 100x slower when running np.searchsorted
    
    
def sorted_xyi_inds(cf):
    """
    First row of each pixel in a peakfile sorted by xyi.

    Sorts cf by xyi if needed. Peaks of pixel xyi_uniq[i] are in rows
    inds[i]:inds[i+1]. Example: xyi = [0,0,0,1,1,2,3,3,4,4,4] gives
    inds = [0,3,5,6,8,11].

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
        Peakfile with an xyi column.

    Returns
    -------
    xyi_uniq : list
        Unique xyi values.
    inds : ndarray
        First row of each unique xyi, with cf.nrows appended.
    """
    
    assert 'xyi' in cf.titles, 'xyi has not been computed. Run add_pixel_labels first'
    
    if not cf.sortedby == 'xyi':
        print('sorting peakfile by xyi...')
        cf.sortby('xyi')
    
    xyi_uniq = np.unique(cf.xyi).tolist()
    inds = np.searchsorted(cf.xyi, xyi_uniq)
    inds = np.append(inds, cf.nrows)  
    return xyi_uniq, inds



def pks_inds(sorted_xyi_array, xyi_list, check_list = False):
    """
    Rows of all peaks in a list of pixels (e.g. a grain mask).

    Slower than pks_inds_fast.

    Parameters
    ----------
    sorted_xyi_array : ndarray
        Sorted xyi column of the peakfile (e.g. cf.xyi).
    xyi_list : list of int
        xyi indices of the pixels.
    check_list : bool
        Check that all pixels of xyi_list are in sorted_xyi_array (slow).

    Returns
    -------
    pks : ndarray
        Rows of the peaks in the peakfile.
    """
    if check_list:
        xyi_uniq = np.unique(sorted_xyi_array)
        assert all([xyi in xyi_uniq for xyi in xyi_list]), 'some pixels in xyi_list not found in sorted_xyi_array'
    
    return np.concatenate([pks_from_px(sorted_xyi_array, xy0, kernel_size=1, debug=0) for xy0 in xyi_list])



def pks_inds_fast(sorted_xyi_array, xyi_list, check_list = False):
    """
    Rows of all peaks in a sorted list of pixels (e.g. a grain mask).

    Pixels with consecutive xyi are searched as one block, which makes it faster
    than pks_inds.

    Parameters
    ----------
    sorted_xyi_array : ndarray
        Sorted xyi column of the peakfile (e.g. cf.xyi).
    xyi_list : list of int
        Sorted xyi indices of the pixels.
    check_list : bool
        Check that all pixels of xyi_list are in sorted_xyi_array (slow).

    Returns
    -------
    pks : ndarray
        Rows of the peaks in the peakfile.
    """
    
    if check_list:
        xyi_uniq = np.unique(sorted_xyi_array)
        assert all([xyi in xyi_uniq for xyi in xyi_list]), 'some pixels in xyi_list not found in sorted_xyi_array'
    
    # find index of pixels bounding continuous line blocks in x direction -> to feed np.seachsorted    
    px_inds_list = [xyi_list[0]]   #first pixel = first pixel from first block
    
    for i,px in enumerate(xyi_list[:-1]):  # loop through px in list
        if xyi_list[i+1] > xyi_list[i]+1:   # if consecutive index values (px in same block), skip
            px_inds_list.extend([xyi_list[i]+1, xyi_list[i+1]])   # add last pixel from block n and first pixel from block n+1 to list
    
    # add last pixel. 2 cases: 
    # 1 - last px is an independent block -> even nb of values in list, create a new block just for the last px
    # 2 - last px belong to previous block which has not been closed yet -> odd nb of values in list, just add last one to close the last block
    if len(px_inds_list)%2 == 0: 
        px_inds_list.extend([xyi_list[-1], xyi_list[-1]+1])
    else:
        px_inds_list.extend([xyi_list[-1]+1])
    

    pkbounds = np.searchsorted(sorted_xyi_array, px_inds_list)
    
    return np.concatenate([np.arange(lb,ub) for lb,ub in zip(pkbounds[::2],pkbounds[1::2])])
    
        
        
def pks_from_px(sorted_xyi_array, xy0, kernel_size=1, debug=0):
    """
    Rows of the peaks of one pixel, or of a kernel of pixels centred on it.

    Parameters
    ----------
    sorted_xyi_array : ndarray
        Sorted xyi column of the peakfile (e.g. cf.xyi).
    xy0 : int
        xyi index of the pixel.
    kernel_size : int
        Odd size of the kernel. 1: the pixel only.
    debug : int
        Print the searchsorted bounds.

    Returns
    -------
    pks : ndarray
        Rows of the peaks in the peakfile.
    """
    # find index positions to pass to np.searchsorted
    xy0 = int(xy0)
    if kernel_size == 1:
        searchsort_inds =  [(xy0,xy0+1)]
        
    else:
        n = kernel_size // 2
        xp, yp = xy0%10000, xy0//10000
        # neighbours with xi < 0 or yi < 0 are outside the map (xyi = -1 is the label of non-located peaks)
        searchsort_inds = [ (xi+10000*yi, xi+10000*yi+1) for yi in range(max(yp-n, 0), yp+n+1) for xi in range(max(xp-n, 0), xp+n+1) ]

    if debug:
        print(f'searchsort_inds: {searchsort_inds}')

    bounds = [np.searchsorted(sorted_xyi_array, inds) for inds in searchsort_inds]  # pks indices boundaries in sorted xyi array
    pks = np.concatenate([np.arange(b[0],b[1]) for b in bounds])             # full pks array
    return pks

    
# Peaks to grain / grain to peaks mapping
###########################################################################
    
def pks_from_grain(cf, g, check_px_inds=False):
    """
    Rows of the peaks of grain g in peakfile cf.

    Sorts cf by xyi if needed.

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
        Peakfile with an xyi column.
    g : ImageD11.grain.grain
        Grain with an xyi_indx attribute (xyi indices of its pixel mask).
    check_px_inds : bool
        Check that all pixels of g.xyi_indx are in cf (slow).

    Returns
    -------
    pks : ndarray
        Rows of the grain peaks in cf.
    """
    
    assert 'xyi_indx' in dir(g)
    
    if not cf.sortedby == 'xyi':
        cf.sortby('xyi')
    
    return pks_inds_fast(cf.xyi, g.xyi_indx, check_list = check_px_inds)

   

def map_grains_to_cf(glist, cf, overwrite=False):
    """
    Map grains to peaks and peaks to grains.

    Adds (or updates) a 'grain_id' column in cf, and sets `g.pksindx`, the rows
    of its peaks, for each grain.

    Parameters
    ----------
    glist : list of ImageD11.grain.grain
        Grains with gid and xyi_indx (pixel mask) attributes.
    cf : ImageD11.columnfile.columnfile
        Peakfile with an xyi column.
    overwrite : bool
        Reset the grain_id column to -1 first.
    """
        
    if 'grain_id' not in cf.titles or overwrite:
        cf.addcolumn(np.full(cf.nrows, -1, dtype=np.int16), 'grain_id')

    for g in tqdm(glist):
        assert hasattr(g, 'gid'), 'grain missing label'
        assert hasattr(g, 'xyi_indx'), 'grain missing pixel mask (xyi_indx)'

        gid = g.__getattribute__('gid')
        pksindx = pks_from_grain(cf, g, check_px_inds=False)  # get peaks from grain g
        # map grain to cf and pks to grain
        cf.grain_id[pksindx] = gid
        g.pksindx = pksindx
                
    print('completed')  


     