"""
Pixel map (Pixelmap): data of a scanning 3DXRD sample on a 2D pixel grid.

Holds per-pixel data columns (phase, orientation, indexing metrics, strain,
...), the phases, the grid and a grain dictionary, with methods to segment
and refine grains, plot maps and save to / load from hdf5.
"""

import os, copy, h5py, tqdm, tempfile
import numpy as np, pylab as pl
import inspect, re

from matplotlib_scalebar.scalebar import ScaleBar
import matplotlib.colors as mcolors

import scipy.ndimage as ndi
import skimage.transform, skimage.morphology

import ImageD11.cImageD11
import ImageD11.columnfile
import ImageD11.grain
import ImageD11.refinegrains
import ImageD11.unitcell
from ImageD11 import friedel_pairs
import ImageD11.sinograms.tensor_map as tensor_map

from orix import plot as opl, quaternion as oq, vector as ovec
from pf3dxrd import crystal_structure, local_indexing, peak_mapping, orientation, refine_ubi

    
       
# Pixelmap Class
###########################################################################
###########################################################################

class Pixelmap:
    """
    Data of a sample on a 2D pixel grid.

    Each data column is a flat array with one entry per pixel (pixel index
    xyi = xi + 10000 * yi), optionally with trailing dimensions.

    Parameters
    ----------
    xbins, ybins : array_like
        Pixel coordinates along x and y.
    h5name : str
        hdf5 file of the pixel map; the dataset name is taken from it.
    """
    
    ##########################
    def __init__(self, xbins, ybins, h5name=None):
        # grid + pixel index
        self.grid = self.GRID(xbins, ybins)
        self.xyi = np.asarray([i + 10000*j for j in ybins for i in xbins]).astype(np.int32)
        self.xi = np.array(self.xyi % 10000, dtype=np.int16)
        self.yi = np.array(self.xyi // 10000, dtype=np.int16)
        
        # phase / grain labeling  + crystal structure information
        self.phases = self.PHASES() 
        self.phase_ids = np.full(self.xyi.shape, -1, dtype=np.int8)   # map of phase_ids
        self.grain_ids = np.full(self.xyi.shape, -1, dtype=np.int16)   # map of grain_ids
        
        # grains
        self.grains = self.GRAINS_DICT()
        
        self.h5name = h5name
        self.dsname = os.path.basename(h5name).split('_x')[0] if h5name else None
    
    def __str__(self):
        return f"Pixelmap:\n size: {self.grid.shape},\n phases: {self.phases.pnames},\n phase_ids: " +\
               f"{self.phases.pids},\n titles: {self.titles()}, \n grains: {len(self.grains.glist)}"
    
    def get(self,attr):
        """Return a copy of attribute `attr`."""
        return self.__getattribute__(attr).copy()

    def get_phase_mask(self, phase):
        """Bool mask of the pixels of phase `phase`."""
        if phase not in self.phases.pnames:
            raise ValueError('phase not in self.phases')
        return self.phase_ids == self.phases.get(phase).phase_id

    def as_grid(self, match_tensor_map=False):
        """
        Copy of the pixel map with all flat (N, ...) columns reshaped to the grid.

        Parameters
        ----------
        match_tensor_map : bool
            Flip both grid axes (old plot convention, kept for older notebooks).
            The unflipped grid is already in TensorMap (Y, X) order.

        Returns
        -------
        Pixelmap
        """
        grid_shape = self.grid.shape_yx   # (ny, nx): flat columns are y outer, x inner
        N = np.prod(grid_shape)
        target = self.copy()

        for name in self.titles():
            val = self.get(name)
            if isinstance(val, np.ndarray) and val.ndim >= 1:
                if val.shape[0] == N:
                    # reshape to the grid layout & flip to match ImageD11 convention
                    reshaped_val = val.reshape((*grid_shape,
                                                *val.shape[1:])
                                              )
                    if match_tensor_map:
                        reshaped_val = np.flip(reshaped_val, axis=(0, 1))
                    setattr(target, name, reshaped_val)
        return target

    def flatten(self):
        """Reshape grid-shaped (ny, nx, ...) columns back to flat arrays, in place. Needed for plotting."""
        def flatten_xy(a):
            return a.reshape(a.shape[0] * a.shape[1], *a.shape[2:])
        assert self.xi.shape == self.grid.shape_yx, 'xmap has the wrong shape. are you sure it is in grid mode?'

        for name in self.titles():
            val = self.get(name)
            val_flat = flatten_xy(val)
            setattr(self,name,val_flat)


    def to_tensor_map(self):
        """
        Export the pixel map to an ImageD11 TensorMap (with IPF maps).

        Pixels with a NaN orientation get phase id -1.

        Returns
        -------
        ImageD11.sinograms.tensor_map.TensorMap
        """
        # export phases
        phase_dict = self.phases.as_dict()
        phase_dict_tmap = {cs.phase_id:cs.to_ImageD11_unitcell() for cs in phase_dict.values()}

        # get xmap as a grid
        xmap_g = self.as_grid()   # (y, x) grid = TensorMap (Y, X) order, no flip (same orientation as plot)
        isnan = np.isnan(np.linalg.det(xmap_g.U))
        xmap_g.phase_ids[isnan] = -1
        
        tmap = tensor_map.TensorMap(maps={t:xmap_g.get(t)[np.newaxis,...] for t in xmap_g.titles()},
                                    phases = phase_dict_tmap,
                                    steps = [1., self.grid.pixel_size, self.grid.pixel_size])
        tmap.get_ipf_maps()
        del xmap_g
        return tmap

    # dependent properties: not saved, recomputed on the fly when needed
    # UB, U, B, metric_tensor (mt), unitcell, dzero_unitcell
    
    
    
    # strain / stress properties: see pf3dxrd.stress 
    #strain_lab, strain_xtal
        
    
    # subclasses
    ###########################################################################
    class GRID:
        """
        Grid of the pixel map: bins, shape, pixel size and unit.

        Parameters
        ----------
        xbins, ybins : array_like
            Pixel coordinates along x and y.
        """
        def __init__(self, xbins, ybins):
            self.xbins = xbins
            self.ybins = ybins
            self.shape = (len(xbins),len(ybins))
            self.nx = len(xbins)
            self.ny = len(ybins)
            self.pixel_size = 1
            self.pixel_unit = 'um'
            # sample coordinates (see create_from_dataset): pixel i is centred at
            # (bin0 + i * ystep - y0) * dty_unit, in pixel_unit, rotation axis at 0.
            # None for maps without dataset information: plots are centred on the map.
            self.y0 = None         # rotation axis position (ds.y0), dty units
            self.bin0 = None       # ds.ybinedges[0], centre of pixel 0, dty units
            self.dty_unit = None   # length of one dty unit in pixel_unit
            
            
        def __str__(self):
            return f"grid: size: {self.shape}, pixel size: {self.pixel_size:.2f} {self.pixel_unit}"

        @property
        def shape_yx(self):
            """Shape of a 2D map array: (ny, nx), as in TensorMap (Y, X)."""
            return (self.ny, self.nx)

        def to_2d(self, a):
            """Reshape a flat (N, ...) column to a (ny, nx, ...) map (view, no copy)."""
            a = np.asarray(a)
            return a.reshape(self.ny, self.nx, *a.shape[1:])

        def scalebar(self):
            """matplotlib-scalebar ScaleBar for map plots."""
            scalebar =  ScaleBar(dx = self.pixel_size,
                                     units = self.pixel_unit,
                                     length_fraction=0.2,
                                     location = 'lower left',
                                     box_color = 'w',
                                     box_alpha = 0.5,
                                     color = 'k',
                                     scale_loc='top')
            return scalebar
        
    
    class PHASES:
        """Phases of the pixel map: one CS attribute per phase name, with pnames and pids lists sorted by phase id."""
        def __init__(self):
            self.notIndexed = crystal_structure.CS(name='notIndexed')
            self.pnames = ['notIndexed']
            self.pids = [-1]
           
        def __str__(self):
            return f"phases: {self.pnames}"
        
        
        def get(self,attr):
            """Return attribute `attr`."""
            return self.__getattribute__(attr)

        def as_dict(self):
            """Phases as a dict {pname: CS}, without 'notIndexed'."""
            return {pname: self.get(pname) for pname in self.pnames if pname != 'notIndexed'}
            
            
            
        def add_phase(self, pname, cs):
            """
            Add a phase, replacing any phase with the same name.

            Parameters
            ----------
            pname : str
                Phase name.
            cs : crystal_structure.CS
                Phase.
            """
            # if this phase name already exists, delete it
            if pname in self.pnames:
                print(pname, ': There is already phase with this name in self.phases. Will overwrite it.')
                self.delete_phase(pname)
                
            # write new phase and update pnames and pids lists    
            setattr(self, pname, cs)
            self.pnames.append(pname)
            self.pids.append(cs.phase_id)
            self.sort_phase_lists()
            
            
        def delete_phase(self, pname):
            """Remove phase `pname`."""
            cs = self.get(pname)
            pid = cs.get('phase_id')
            path = cs.get('cif_path')
            self.pnames = [p for p in self.pnames if p != pname]
            self.pids = [i for i in self.pids if i != pid]
            delattr(self, pname)
            self.sort_phase_lists()
             
                   
        def sort_phase_lists(self):
            """Sort pnames and pids by phase id."""
            sorted_pids = [l1 for (l1, l2) in sorted(zip(self.pids, self.pnames), key=lambda x: x[0])]
            sorted_pnames = [l2 for (l1, l2) in sorted(zip(self.pids, self.pnames), key=lambda x: x[0])]
            self.pids = sorted_pids
            self.pnames = sorted_pnames
            
            
            
    class GRAINS_DICT:
        """Grains of the pixel map: dict {grain id: ImageD11.grain.grain}, with gids and glist."""
        def __init__(self):
            self.dict = {}
            self.gids = list(self.dict.keys())
            self.glist = list(self.dict.values())
            
            
        def __str__(self):
            return f"nb grains: {len(self.glist)}"
        
        
        def get(self,prop, grain_ids):
            """Property `prop` of grain `grain_ids`."""
            g = self.dict[grain_ids]
            return g.__getattribute__(prop)
        
            
        def get_all(self, prop, pname=None):
            """
            Property `prop` of all grains, as an array.

            Parameters
            ----------
            prop : str
                Grain attribute, e.g. 'ubi'.
            pname : str, optional
                Keep only grains of this phase. Default: all grains.
            """
            if pname is None:
                glist = self.glist
            else:
                glist = self.select_by_phase(pname)
            return np.array( [g.__getattribute__(prop) for g in glist] )
        
        
        def select_by_phase(self, pname):
            """List of the grains of phase `pname`."""
            gsel = [g for g in self.glist if g.phase == pname]
            return gsel
        
        
        def add_prop(self, prop, grain_ids, val):
            """Set attribute `prop` to `val` on grain `grain_ids`."""
            g = self.dict[grain_ids]
            setattr(g, prop, val)
        
                     
        def plot_grains_prop(self, prop, s_factor=10, autoscale=False, percentile_cut=[5,95], out=False, **kwargs):
            """
            Scatter plot of grains at their centroid, coloured by a scalar property, size by grain size.

            Parameters
            ----------
            prop : str
                Scalar grain property (e.g. 'grainsize', 'GOS'). 'strain' or 'stress'
                plots all components in one figure.
            s_factor : float
                Marker size = grainsize / s_factor.
            autoscale : bool
                Colour scale from the distribution of each component.
            percentile_cut : list of float
                [low, up] percentiles for autoscale.
            out : bool
                Return the figure.
            **kwargs
                Passed to matplotlib.
            """
            
            try:
                cen = self.get_all('centroid')
                gs = self.get_all('grainsize')
            except:
                print('missing grainSize or centroid position')
                return
            
            if prop not in 'strain,stress'.split(','): 
                assert np.all( [hasattr(g, prop) for g in self.glist] )
                colorsc = self.get_all(prop) # color scale defined by selected property
        
                fig = pl.figure(figsize=(6,6))
                ax = fig.add_subplot(111, aspect='equal')
                ax.set_axis_off()
                sc = ax.scatter(cen[:,0], cen[:,1], s = gs/s_factor, c = colorsc, **kwargs)
                ax.set_title(prop)
                cbar = pl.colorbar(sc, ax=ax, orientation='vertical', pad = 0.05, shrink=0.65)
                cbar.formatter.set_powerlimits((-1, 1)) 
            
            else:
                vals = self.get_all(prop)
                if prop == 'strain':
                    titles = 'e11,e22,e33,e23,e13,e12'.split(',')
                else:
                    titles = 's11,s22,s33,s23,s13,s12'.split(',')
                
                fig, ax = pl.subplots(2,3, figsize=(10,7), sharex=True, sharey=True)
                ax = ax.flatten()
                
                for i, (a,t) in enumerate(zip(ax, titles)):
                    a.set_aspect('equal')
                    a.set_axis_off()
                    x = vals[:,i]
                    low, up = np.percentile(x, (percentile_cut[0],percentile_cut[1]))
    
                    # plots
                    if autoscale:
                        med = np.median(x)
                        norm=pl.matplotlib.colors.CenteredNorm(vcenter=med, halfrange=max(up - med, med - low))
                        sc = a.scatter(cen[:,0], cen[:,1], s = gs/s_factor, c = x, norm=norm, **kwargs)
                    else:
                        sc = a.scatter(cen[:,0], cen[:,1], s = gs/s_factor, c = x, **kwargs)
                    a.set_title(t)
            
                    # colorbar
                    cbar = pl.colorbar(sc, ax=a, orientation='vertical', pad=0.04, shrink=0.65)
                    cbar.formatter.set_powerlimits((-1, 1)) 
            
            # Adjust layout
            fig.tight_layout()
            fig.suptitle('grain scatterplot - '+prop, y=1.0)
                    
            if out:
                return fig
            
            
            
        def hist_grains_prop(self, prop, percentile_cut=[2,98], nbins = 100, out=False, **kwargs):
            """
            Histogram of a scalar grain property.

            Parameters
            ----------
            prop : str
                Scalar grain property (e.g. 'GOS', 'grainsize').
            percentile_cut : list of float
                [low, up] percentiles to trim the distribution.
            nbins : int
                Number of bins.
            out : bool
                Return the figure.
            **kwargs
                Passed to matplotlib.
            """
            
            assert np.all( [hasattr(g, prop) for g in self.glist] )
            x = self.get_all(prop) 
            low, up = np.percentile(x, (percentile_cut[0],percentile_cut[1]))
            bins = np.linspace(low,up, nbins)
        
            fig = pl.figure(figsize=(6,6))
            ax = fig.add_subplot(111)
            h = ax.hist(x, bins, **kwargs)
            ax.vlines(np.median(x), ymin=0, ymax=h[0].max(), colors='r', label='median')
            ax.set_xlim(low, up)
            ax.set_title(prop)
            
            # Adjust layout
            fig.tight_layout()
            fig.suptitle('distribution - '+prop, y=1.0)
            
            if out:
                return fig

                

    # methods
    ###########################################################################
    def add_data(self, data, datacolname):
        """
        Add (or replace) data column `datacolname`.

        `data` should be an array of shape (nx*ny, ...); lists may work.
        """
        assert len(data) == self.grid.nx * self.grid.ny
        setattr(self, datacolname, data)
        
        
        
    def rename_data(self, oldname, newname):
        """Copy data column `oldname` to `newname` and remove `oldname`."""
        data = self.__getattribute__(oldname)
        setattr(self, newname, data)
        delattr(self, oldname)
        
        
        
    def titles(self):
        """Names of the data columns."""
        return [t for t in self.__dict__.keys() if t not in ['grid', 'phases', 'grains', 'h5name','dsname'] ]
        
    
    
    def copy(self):
        """Deep copy of the pixel map."""
        pxmap_new = copy.deepcopy(self)
        return pxmap_new


    def update_pixels(self, datacolname, newvals, xyi_indx=None, selection_mask=None, debug=False):
        """
        Update some pixels of a data column, leaving the others unchanged.

        Pixels are selected by xyi index or by a bool mask; with neither, the whole
        column is replaced.

        Parameters
        ----------
        datacolname : str
            Data column.
        newvals : array_like
            New values, one per selected pixel.
        xyi_indx : array of int, optional
            xyi of the pixels to update.
        selection_mask : array of bool, optional
            Mask of the pixels to update, same length as the column.
        debug : bool
            Print details.
        """

        # ---- sanity checks ----
        if datacolname not in self.titles():
            raise KeyError(f"Data column '{datacolname}' not found")

        # ---- retrieve data (make a copy to avoid side effects) ----
        dat = np.array(self.get(datacolname), copy=True)
        n_pix = dat.shape[0]

        # ---- build pixel index array ----
        if xyi_indx is None and selection_mask is None:
            pxindx = np.arange(n_pix)

        elif selection_mask is not None:
            selection_mask = np.asarray(selection_mask, dtype=bool)
            if len(selection_mask) != n_pix:
                raise ValueError("selection_mask has incorrect length")
            pxindx = np.flatnonzero(selection_mask)

        else:
            xyi_indx = np.asarray(xyi_indx)
            if not np.all(np.isin(xyi_indx, self.xyi)):
                raise ValueError("Some xyi_indx values not found in map")

            # robust mapping from xyi value → pixel index
            lookup = {v: i for i, v in enumerate(self.xyi)}
            pxindx = np.array([lookup[v] for v in xyi_indx], dtype=int)

        if debug:
            print(f"Updating {len(pxindx)} pixels "
                  f"(min={pxindx.min()}, max={pxindx.max()})")

        # ---- validate newvals shape ----
        newvals = np.asarray(newvals)

        if dat.ndim == 1:
            if newvals.shape != (len(pxindx),):
                raise ValueError("newvals must have shape (N,)")
            dat[pxindx] = newvals.astype(dat.dtype)

        else:
            if newvals.shape != (len(pxindx),) + dat.shape[1:]:
                raise ValueError(
                    f"newvals must have shape {(len(pxindx),) + dat.shape[1:]}"
                )
            dat[pxindx, ...] = newvals.astype(dat.dtype)

        # ---- write back ----
        setattr(self, datacolname, dat)
    
            
    def update_grains_pxindx(self, mask=None, update_map=False):
        """
        Remove pixels from grain masks (pxindx, xyi_indx) where `mask` is False.

        Useful to drop bad pixels (high misorientation, few indexed peaks, high
        drlv2, ...).

        Parameters
        ----------
        mask : array of bool, shape (nx*ny,)
            Pixels to keep.
        update_map : bool
            Also update the grain_ids column.
        """
        
        if mask is None:
            mask = np.full(self.xyi.shape, True)
    
        assert mask.shape == self.xyi.shape # make sure mask is the good size
    
        for gi,g in tqdm.tqdm(zip(self.grains.gids, self.grains.glist)):
            gm = np.all([mask, self.grain_ids==gi], axis=0)  # select pixels for each grain
            g.pxindx = np.argwhere(gm)[:,0].astype(np.int32)  # reassign pxindx
            g.xyi_indx = self.xyi[g.pxindx].astype(np.int32)    # pixel labeling using XYi indices. needed to select peaks from cf
        # update grain ids
        if update_map:
            self.grain_ids[~mask] = -1
        
        
        
    def filter_by_phase(self, pname):
        """
        New pixel map with only phase `pname`.

        Deep copy in which pixels of other phases are reset; h5name is changed so
        the original file is not overwritten.

        Returns
        -------
        Pixelmap
        """
        
        # make a copy of pixelmap
        xmap_p = self.copy()
        xmap_p.h5name = self.h5name.replace('.h5','_'+pname+'.h5')
        # select phase
        phase = xmap_p.phases.get(pname)
        pid = phase.phase_id
        
        # update columns
        for datacolname in self.__dict__.keys():
            if datacolname in ['grid', 'xyi', 'xi', 'yi', 'phases', 'h5name', 'grains', 'dsname']:
                continue
            
            msk = self.get_phase_mask(pname)
            array = self.get(datacolname)
            
            if 'strain' in datacolname or 'stress' in datacolname:
                new_array = np.full(array.shape, float('inf'))
            elif datacolname == 'phase_ids' or datacolname == 'grain_ids':
                new_array = np.full(array.shape, -1, dtype=int)
            else:
                new_array = np.zeros_like(array)
                
            new_array[msk] = array[msk]
            xmap_p.add_data(new_array, datacolname)
        
        # update phases
        for p in xmap_p.phases.pnames:
            if p == 'notIndexed' or p == pname:
                continue
            xmap_p.phases.delete_phase(p)
            
        # update grain list
        glist = xmap_p.grains.select_by_phase(pname)
        xmap_p.grains.dict = {g.gid:g for g in glist}
        xmap_p.grains.glist = list(xmap_p.grains.dict.values())
        xmap_p.grains.gids = list(xmap_p.grains.dict.keys())  
        
        return xmap_p
    
    
    
    def add_grains_from_map(self, pname, Ucol='U', overwrite=False):
        """
        Create grains from the grain masks in grain_ids and add them to self.grains.

        The starting grain UBI is inv(U_mean B_med): U_mean is the orix mean of
        the pixel orientations, B_med comes from the median pixel unit cell. Refine
        it afterwards with map_pks_to_grains and refine_grain_ubis, which need the
        peakfile used for indexing.

        Parameters
        ----------
        pname : str
            Phase name.
        Ucol : str
            Orientation column.
        overwrite : bool
            Reset the grain dictionary first.
        """
        
        assert 'UBI' in self.__dict__.keys()
              
        # crystal structure
        cs = self.phases.get(pname)
        pid = cs.phase_id
        sym = cs.orix_phase.point_group.laue
        
        # masks for pixel selection
        pm = np.any([self.get_phase_mask(pname), self.get_phase_mask('notIndexed')], axis=0) # phase mask. 
        isUBI = ~np.isnan(np.trace(self.UBI, axis1=1, axis2=2))   # mask for pixels that have a consistent unit cell matrix assigned
        #isUBI = np.asarray( [np.trace(ubi) != -3 for ubi in self.UBI] )   
      
        # list of unique grain_ids for the selected phase
        gid_u = np.unique(self.grain_ids[pm]).astype(np.int16)  
        
        # if overwrite, re-initialize grains dict. Otherwise, keep existing grains in grains dict and append new ones
        if overwrite:
            self.grains.__init__()
        
        # loop through unique grain_ids: for each unique grain_ids, select pixels, compute mean orientation and grain properties 
        ########################################
        for i in tqdm.tqdm(gid_u):
            # skip notindexed domains
            if i == -1:
                continue  
            # selection mask
            gm = self.grain_ids==i
            
            # compute mean grain orientation (use quaternion space for this) and return it as a matrix U_g
            U = self.get(Ucol).copy()
            U[np.isnan(U)] = 0    # nan cause issues with np.linalg
            ori_gi_mask = oq.Orientation.from_matrix(U[pm*gm*isUBI], symmetry = sym)
            ori_mean = ori_gi_mask.mean()
            ori_mean.symmetry = cs.orix_phase.point_group.laue
            ori_mean = ori_mean.map_into_symmetry_reduced_zone()
            U_g = ori_mean.to_matrix()
        
            # compute median B matrix
            uc_med = np.nanmedian(self.unitcell[pm*gm*isUBI], axis=0)
            try:    
                B_med = ImageD11.unitcell.unitcell(uc_med).B
            except Exception as e:
                print(f'grain_ids:{i}: {e}, {uc_med}')
                self.grain_ids[gm] = -1  # reset grain_ids in xmap
                continue
                
            # compute mean ubi and create new grain
            try:
                UBI_g = np.linalg.inv(U_g.dot(B_med))[0]
                UBI_g = fixhandedness(UBI_g)
            except np.linalg.LinAlgError as e:
                print(f'grain_ids:{i}: {e}')
                self.grain_ids[gm] = -1  # reset grain_ids in xmap
                continue
    
            try:
                g = ImageD11.grain.grain(UBI_g)  
            except Exception as e:
                print(f'grain_ids:{i}:{e},{uc_med}')
                self.grain_ids[gm] = -1  # reset grain_ids in xmap
                continue
            
            # grain to xmap mapping
            g.gid = i
            g.phase = pname
            g.pxindx = np.argwhere(gm*isUBI)[:,0].astype(np.int32)  # pixel indices in grainmap matching with this grain
            g.grainsize = len(g.pxindx)
            g.surf = g.grainsize * self.grid.pixel_size**2  # grain surface in pixel_unit square
            g.xyi_indx = self.xyi[g.pxindx]    # pixel labeling using XYi indices. needed to select peaks from cf
            

            # Grain orientation spread: compute misorientation angle and take the median over the grain
            try:
                og = oq.Orientation.from_matrix(g.U, symmetry = sym)
                #opx = oq.Orientation.from_matrix(self.U[gm*isUBI], symmetry=sym)
                misOrientation = og.angle_with(ori_gi_mask, degrees=True)
                g.GOS = np.median(misOrientation)  # grain orientation spread
            except Exception as e:
                print(f'grain_ids:{i}:error computing misorientations')
                self.grain_ids[gm] = -1  # reset grain_ids in xmap
                continue
                
            # grain centroid
            cx = np.average(self.xi[g.pxindx], weights = self.nindx[g.pxindx])
            cy = np.average(self.yi[g.pxindx], weights = self.nindx[g.pxindx])
            g.centroid = np.array([cx,cy])
                
            # add grain to grains dict
            self.grains.glist.append(g)
            self.grains.gids.append(g.gid)
        
        # update grains dict
        self.grains.dict = dict(zip(self.grains.gids, self.grains.glist))
        
        
        
    def map_pks_to_grains(self, pname, cf, overwrite=False):
        """
        Map peaks to the grains of phase `pname`.

        Updates the grain_ids column of cf and grain.pksindx for each grain (see
        peak_mapping.map_grains_to_cf).

        Parameters
        ----------
        pname : str
            Phase name.
        cf : ImageD11.columnfile.columnfile
            Peakfile used for indexing.
        overwrite : bool
            Reset the grain_ids column of cf first.
        """
        glist = self.grains.select_by_phase(pname)        
        print('peaks to grains mapping...')
        peak_mapping.map_grains_to_cf(glist, cf, overwrite=overwrite)
        self.grains.dict = dict(zip(self.grains.gids, self.grains.glist))
    
    
    
    def refine_grain_ubis(self, pname, cf, hkl_tol=0.3, ncpu=1, chunksize=10, useInts=False):  
        """
        Refine the UBI of each grain of phase `pname` with its peaks.

        Updates UBI, U and indexing metrics as grain attributes and plots the
        metrics (see refine_ubi.refine_grains_ubis).

        Parameters
        ----------
        pname : str
            Phase name.
        cf : ImageD11.columnfile.columnfile
            Peakfile used for indexing, sorted by xyi.
        hkl_tol : float
            hkl tolerance; use a large value for grains with orientation spread.
        ncpu : int
            Number of worker processes.
        chunksize : int
            Grains per task.
        useInts : bool
            Compute the intensity correlation.

        Returns
        -------
        stats : dict
            Statistics of the refinement metrics.
        """
        glist = self.grains.select_by_phase(pname)
        cs = self.phases.get(pname)

        if cf.sortedby!='xyi':
            raise ValueError(
                "cf not sorted by xyi. peaks to grains assignment has probably corrupted"
                "run cf.sortby('xyi') then self.map_pks_to_grain() to fix the peaks to grain mapping"
            )
        
        refined_glist = refine_ubi.refine_grains_ubis(cf, glist, ncpu, chunksize, hkl_tol, cs, useInts)
        
        # update self.grains.glist and self.grains.dict
        id_to_grain = {g.gid: g for g in refined_glist}
        for i, g in enumerate(self.grains.glist):
            if g.gid in id_to_grain:
                self.grains.glist[i] = id_to_grain[g.gid]
        self.grains.dict = dict(zip(self.grains.gids, self.grains.glist))

        # plot refinement stats
        # refined grains list to a results dict compatible with compute_refinement_stats.
        attrs = ['ubi', 'nindx', 'drlv2', 'completeness', 'I_indexed', 'I_corr']
        results = {g.gid:
                   [getattr(g, a, np.nan) for a in attrs]
                   for i, g in enumerate(refined_glist)
                  }
                   
        stats, fig = refine_ubi.compute_refinement_stats(results)
        return stats
    
    
    
    def refine_px_ubis(self, pname, cf, UBI_col='UBI', hkl_tol=0.1, useInts=False,
                       kernel_size=1, ncpu = 1, chunksize=50):
        """
        Refine the pixel UBIs of phase `pname` and update the pixel map.

        Parameters
        ----------
        pname : str
            Phase name.
        cf : ImageD11.columnfile.columnfile
            Peakfile sorted by xyi.
        UBI_col : str
            UBI column.
        hkl_tol : float
            hkl tolerance.
        useInts : bool
            Compute the intensity correlation.
        kernel_size : int
            Odd kernel size for peak selection around each pixel.
        ncpu : int
            Number of worker processes.
        chunksize : int
            Pixels per task.

        Returns
        -------
        stats : dict
        fig : matplotlib Figure
        """
        # pixel selection
        cs = self.phases.get(pname)
        pid = cs.phase_id
        
        sel = self.get_phase_mask(pname)
        pxlist = self.xyi[sel]
        UBIs = self.get(UBI_col)[sel]

        # run refinement
        res = refine_ubi.refine_px_ubis(cf, pxlist, UBIs, ncpu=ncpu, chunksize=chunksize, hkl_tol=hkl_tol,
                                        cs=cs, useInts=useInts, kernel_size=kernel_size)

        local_indexing.update_xmap(self, pxlist, res, pname, drlv2_max = 1, overwrite = False)        
        stats, fig = refine_ubi.compute_refinement_stats(res)
        return stats, fig
    
    
    def calcGrains(self, pname, Ucol='U', threshold_deg=10, min_grain_size=3, update_grain_ids = True):
        """
        Segment grains of phase `pname` with a misorientation threshold.

        See orientation.segment_grains. Adds or updates the columns:

        - grain_ids : new labels, added after the existing ones (other phases are
          not changed). Only if update_grain_ids.
        - gb_mask_<pname> : grain boundary mask.
        - gb_angle_<pname> : grain boundary misorientation (deg).

        Parameters
        ----------
        pname : str
            Phase name.
        Ucol : str
            Orientation column.
        threshold_deg : float
            Misorientation threshold (deg).
        min_grain_size : int
            Minimum grain size (pixels).
        update_grain_ids : bool
            Update grain_ids; otherwise only compute grain boundaries.
        """
        phase_mask = self.get_phase_mask(pname)

        # run segment_grains from orientation module
        grain_ids, gb_mask, gb_misorientation = orientation.segment_grains(self, pname, Ucol, threshold_deg, min_grain_size)
        grain_ids = grain_ids.flatten()
        gb_mask = gb_mask.flatten()
        gb_misorientation = gb_misorientation.flatten()

        # add grain boundary columns
        self.add_data(gb_mask,f'gb_{pname}')
        self.add_data(gb_misorientation,f'gb_misorientation_{pname}')
    
        # update grain_ids column
        if update_grain_ids:
            if self.grain_ids.max() == -1:
                grain_ids = np.where(grain_ids > 0, grain_ids, -1)
            else:
                grain_ids = np.where(grain_ids > 0, grain_ids + self.grain_ids.max() + 1, -1)
          
            self.update_pixels('grain_ids', grain_ids[phase_mask], selection_mask=phase_mask)
        


    def calcKAM(self, pname, Ucol='U', kernel_size=3, threshold_deg=1, mode='mean', use_numba_acceleration=True):
        """
        Kernel average misorientation of phase `pname`, added as column KAM_<pname>.

        Parameters are those of orientation.local_misorientation.
        """
        assert pname in self.phases.pnames, 'phase name not recognized'
        phase_mask = self.get_phase_mask(pname)
        
        kam = orientation.local_misorientation(self, pname, Ucol, kernel_size, threshold_deg, mode, use_numba_acceleration)
        kam = kam.flatten()
        kam[~phase_mask] = 0
        self.add_data(kam,f'KAM_{pname}')


    def calcGROD(self, pname=None, pixel_orientation="U", reference_frame="sample", axis_coordinates="cartesian", degrees=True):
        """
        Grain reference orientation deviation for the grains in self.grains.

        Adds columns GROD_angle and GROD_axis_xyz or GROD_axis_polar. Parameters
        are those of orientation.compute_GROD.
        """
        if not self.grains.glist:
            print('no grains in xmap.grains. use calcGrain and add_grains_from_map to create a grain list')
            return

        GROD = orientation.compute_GROD(self, pname, pixel_orientation, reference_frame, axis_coordinates, degrees=degrees)
        for k,v in GROD.items():
            if f'GROD_{k}' not in self.titles() or pname is None:
                self.add_data(v, f'GROD_{k}')
            else:
                pm = self.get_phase_mask(pname)
                self.update_pixels(f'GROD_{k}', v[pm], selection_mask=pm)
    
        
    
    def map_grain_prop(self, prop, pname=None, debug=0):
        """
        Map a grain property on the grid, as new column '<prop>_g'.

        Each pixel of a grain mask gets the grain value. 'strain' or 'stress' maps
        all tensor components in one array. For grain misorientation, see
        calcGROD.

        Parameters
        ----------
        prop : str
            Grain attribute (U, UBI, unitcell, grainsize, ...).
        pname : str, optional
            Phase name.
        debug : int
            Print details.
        """
        
        # Initialize new array
        #####################################
        array_shape = [ self.grid.nx * self.grid.ny ]  # size of pixelmap
        
        if any([s in prop for s in 'stress,strain,eps,sigma'.split(',')]):   # special case for stress / strain related data
            prop_name = prop+'_g'
            prop_shape = list( self.grains.get_all(prop, pname).shape[1:] )
            array_shape.extend(prop_shape)
            newarray = np.full(array_shape, np.inf)  # default value = inf to avoid confonding zero strain / stress with no data
        else:
            prop_shape = list( self.grains.get_all(prop, pname).shape[1:] )
            prop_name = str(prop)+'_g'  # add g suffix to make it clear it is derived from a grain property
            array_shape.extend(prop_shape)
        
            # special values to initialize grain/phase id: -1. Default: 0
            if any([s in prop for s in 'gid,grain_id,phase_id'.split(',')]):
                init_val = -1
            elif any([s in prop for s in 'I1,J2,P_hyd,von_Mises'.split(',')]):
                init_val = np.inf
            else:
                init_val = 0
            
            # dtype: float (default) or int 
            dtype = int if np.issubdtype(np.asarray(self.grains.get_all(prop)).dtype, np.integer) else float
            
            newarray = np.full(array_shape, init_val, dtype = dtype)
            
                
        # update with values from grains in graindict
        #####################################  
        for gi,g in tqdm.tqdm(zip(self.grains.gids, self.grains.glist)):
            if (g.phase != pname) and pname is not None:
                continue
                
            gm = self.grain_ids == gi
            #gm = np.argwhere(gid_map == gi).T[0]  # grain mask
            
            # fill newarray. Different cases depending of prop shape
            if len(prop_shape) == 0:
                newarray[gm] = self.grains.get(prop,gi)
            else:
                newarray[gm,:] = self.grains.get(prop,gi)
    
        # add newarray to pixelmap
        self.add_data(newarray, prop_name)

                  
    def plot(self, prop, alpha_scale=None, bad_px_mask = None, phase=None, label=None, dim=0,
             autoscale=False, hist_tails_cut = [2,98], smooth=False, mf_size=1,
             show_gb=False, gb_res_fact = 1, gb_color='k', bad_px_color='grey',
             save=False, hide_cbar=False, out=False, ax=None, figsize=None, **kwargs):
        """
        Colour map of a data column (pcolormesh).

        Parameters
        ----------
        prop : str or callable
            Data column, or function of the pixel map, e.g. 'Npks' or
            lambda xmap: xmap.Npks.
        alpha_scale : str or callable, optional
            Transparency layer, scalar between 0 and 1.
        bad_px_mask : array of bool, optional
            Pixels shown in bad_px_color.
        phase : str, optional
            Show only this phase. Needed for grain boundaries.
        label : str, optional
            Colour bar label. Default: prop.
        dim : int
            Component to plot for (nx*ny, M) columns.
        autoscale : bool
            Colour scale from the distribution.
        hist_tails_cut : list of float
            [low, up] percentiles for autoscale.
        smooth : bool
            Median filter.
        mf_size : int
            Median filter size.
        show_gb : bool
            Overlay grain boundaries.
        gb_res_fact, gb_color :
            See add_grain_boundaries.
        bad_px_color : str
            Colour of bad pixels.
        save : bool
            Save the figure (ignored if ax is given).
        hide_cbar : bool
            Hide the colour bar.
        out : bool
            Return (fig, ax, mappable).
        ax : matplotlib Axes, optional
            Draw into these axes (used by plot_all_maps).
        figsize : tuple, optional
            Figure size.
        **kwargs
            Passed to matplotlib.
        """
        # xmap grid
        nx, ny = self.grid.nx, self.grid.ny
        xb, yb = self.grid.xbins, self.grid.ybins
        
        # define data to plot
        if callable(prop):
            data = prop(self).copy()
            if label is None:
                label = get_lambda_expression(prop)
        else:
            data = self.get(prop).copy()
            if label is None:
                label = prop

        # phase selection + bad px mask
        if phase is not None:
            pm = self.get_phase_mask(phase)
            unassigned = data[self.phase_ids == -1]
            if len(unassigned):
                default_val = unassigned[0]
            else:
                default_val = np.nan if np.issubdtype(data.dtype, np.floating) else -1
            data[~pm] = default_val

        # reshape
        if len(data.shape) == 1:
            data2D = self.grid.to_2d(data)
            title = f'{label}'
        else:
            data2D = self.grid.to_2d(data[:,dim])
            title = f'{label}_{dim}'
        #smooth
        if smooth:
            data2D = ndi.median_filter(data2D, size=mf_size)
        # define alpha (transparency)
        if callable(alpha_scale):
            alpha2D = self.grid.to_2d(alpha_scale(self))
        elif alpha_scale is not None:
            alpha2D = self.grid.to_2d(self.get(alpha_scale))

        # define mask for bad px
        if bad_px_mask is not None:
            if callable(bad_px_mask):
                bad_px_mask = bad_px_mask(self)
            if phase is not None:
                bad_px_mask[~pm] = 0
            bad2D = self.grid.to_2d(bad_px_mask)
        
        # plot
        ###########
        standalone = ax is None
        if standalone:
            fig = pl.figure(figsize=figsize or (8, 8))
            ax = fig.add_subplot(111, aspect='equal')
            ax.set_axis_off()
        else:
            fig = ax.figure
            ax.set_axis_off()

        # scaling cmap
        m = np.all([data != 0, data != -1, np.isfinite(data)], axis=0) if autoscale else None
        if autoscale and m.any():
            low, up = np.percentile(data[m], hist_tails_cut)
        else:   # no autoscale, or no valid data (e.g. all NaN)
            low, up = kwargs.get('vmin'), kwargs.get('vmax')

        plot_kwargs = {k: v for k, v in kwargs.items() if k not in ('vmin', 'vmax')} # exclude vmin/vmax to avoid TypeError
       
        # pcolormesh plot
        if alpha_scale is not None:
            rgba, cmap, norm = data_to_rgba(data2D, alpha=alpha2D, vmin=low, vmax=up, **plot_kwargs)
            clean_kwargs = {k: v for k, v in plot_kwargs.items() if k not in ('cmap', 'norm')}
            im = ax.pcolormesh(xb, yb, rgba, rasterized=True, **clean_kwargs)
            mappable = pl.cm.ScalarMappable(norm=norm, cmap=cmap)
        else:
            im = ax.pcolormesh(xb, yb, data2D, vmin=low, vmax=up, rasterized=True, **plot_kwargs)  # x right, y up: same orientation as TensorMap.plot
            mappable = im
        # add bad px mask
        if bad_px_mask is not None:
            ax.pcolormesh(xb, yb, bad2D, rasterized=True, cmap=mcolors.ListedColormap(['none',bad_px_color]))
        # add grain boundaries
        if show_gb:
            assert phase is not None, "you need to select a phase to show grain boundaries"
            self.add_grain_boundaries(phase, ax=ax, resolution_factor=gb_res_fact, gb_color=gb_color)
        
        ax.set_title(title if standalone else f"{self.dsname}\n{title}")
        ax.add_artist(self.grid.scalebar())
            
        if standalone:
            fig.suptitle(self.dsname, y=.9)
        
        # colorbar
        if not hide_cbar:
            if label is not None and 'phase_id' in label:
                cbar = pl.colorbar(mappable, ax=ax, orientation='vertical', pad=0.08, shrink=0.7, ticks=self.phases.pids)
                cbar.ax.set_yticklabels(self.phases.pnames)
                cbar.ax.set_rasterized(True)
            else:
                cbar = pl.colorbar(mappable, ax=ax, orientation='vertical', pad=0.08, shrink=0.7, label=label)
                cbar.ax.set_rasterized(True)
                try:
                        cbar.formatter.set_powerlimits((-1, 1))
                except:
                    pass
            fig.cbar=cbar
                
        if standalone:
            fig.suptitle(self.dsname, y=1.)
        if save and standalone:
            self.saveplot(fig, title)
        if out:
            return fig, ax, mappable
            
            
            
    def plot_strain_stress(self, datacolname, phase=None, autoscale=True, hist_tails_cut = [2,98], show_gb=False,
                          gb_res_fact=1, gb_color='k', save=False, hide_cbar=False, smooth=False, mf_size=1, out=False, **kwargs):
        """
        Plot the six strain or stress components in one figure.

        Parameters
        ----------
        datacolname : str
            Column of shape (N, 6), components in the order e11, e22, e33, e23,
            e13, e12.
        phase : str, optional
            Show only this phase. Needed for grain boundaries.
        autoscale : bool
            Colour scale from the distribution of each component.
        hist_tails_cut : list of float
            [low, up] percentiles for autoscale.
        show_gb : bool
            Overlay grain boundaries.
        gb_res_fact, gb_color :
            See add_grain_boundaries.
        save : bool
            Save the figure.
        hide_cbar : bool
            Hide the colour bars.
        smooth : bool
            Median filter.
        mf_size : int
            Median filter size.
        out : bool
            Return the figure.
        **kwargs
            Passed to matplotlib.
        """
        
        nx, ny = self.grid.nx, self.grid.ny 
        xb, yb = self.grid.xbins, self.grid.ybins
        data_array = self.get(datacolname)
        
        if phase is not None:
            mask = self.get_phase_mask(phase).copy()
            data_array[~mask] = np.inf
        
        # figures layout
        fig, ax = pl.subplots(2,3, figsize=(10,7), sharex=True, sharey=True)
        ax = ax.flatten()
        
        if any(['strain' in datacolname, 'eps' in datacolname]):
            titles = 'e11,e22,e33,e23,e13,e12'.split(',')
            main_title = 'strain_components'
            if 'voigt' in datacolname:
                data_array = data_array * np.array([1,1,1,1/2,1/2,1/2])
        elif any(['stress' in datacolname, 'sigma' in  datacolname]):
            titles = 's11,s22,s33,s23,s13,s12'.split(',')
            main_title = 'stress_components'
        else:
            print('data name not recognized. Should contain either "strain"/"eps" or "stress"/"sigma"')
            return
                  
        # loop through strain / stress components and plot them in map
        for i, (a,t) in enumerate(zip(ax, titles)):
            a.set_aspect('equal')
            a.set_axis_off()
            x = self.grid.to_2d(data_array[:,i])
            if smooth:
                x = ndi.median_filter(x, size=mf_size)
            xc = data_array[:, i]
            x_u = np.unique(xc[np.isfinite(xc)])  # select unique values of this component to get distribution across grains

            # plots
            if autoscale:
                low, up = np.percentile(x_u, (hist_tails_cut[0],hist_tails_cut[1]))
                med = np.median(x_u)
                norm=pl.matplotlib.colors.CenteredNorm(vcenter=med, halfrange=max(up - med, med - low))
                im = a.pcolormesh(xb, yb, x, norm=norm, rasterized=True, **kwargs)
            else:
                im = a.pcolormesh(xb, yb, x, rasterized=True, **kwargs)
            a.set_title(t)
            
            if show_gb:
                assert phase is not None, "you need to select a phase to show grain boundaries"
                self.add_grain_boundaries(phase, ax=a, resolution_factor=gb_res_fact, gb_color=gb_color)
            
            # colorbar
            if not hide_cbar:
                cbar = pl.colorbar(im, ax=a, orientation='vertical', pad=0.04, shrink=0.7)
                cbar.formatter.set_powerlimits((-1, 1)) 
                cbar.ax.set_rasterized(True)
            
        # Adjust layout
        fig.tight_layout()
        fig.suptitle(f'{main_title} – {self.dsname}', y=1.0)

        if save:
            self.saveplot(fig, main_title)
        if out:
            return fig
            
        
    ## To remove: replace with function to compute distribution + summary statistics for a selected property of the map    
    def hist_strain_stress(self, datacolname, percentile_cut=[2,98], nbins=100, save=False, out=False, **kwargs):
        """
        Histograms of the six strain or stress components (Voigt notation).

        Parameters
        ----------
        datacolname : str
            Column of shape (N, 6), components in the order e11, e22, e33, e23,
            e13, e12.
        percentile_cut : list of float
            [low, up] percentiles to trim the distributions.
        nbins : int
            Number of bins.
        save : bool
            Save the figure.
        out : bool
            Return the figure.
        **kwargs
            Passed to matplotlib.
        """
        
        data_array = self.get(datacolname)
        # figures layout
        fig, ax = pl.subplots(2,3, figsize=(10,6))
        ax = ax.flatten()
        
        if any(['strain' in datacolname, 'eps' in datacolname]):
            titles = 'e11,e22,e33,e23,e13,e12'.split(',')
            main_title = 'strain_components_histogram'
            if 'voigt' in datacolname:
                data_array = data_array * np.array([1,1,1,1/2,1/2,1/2])
        elif any(['stress' in datacolname, 'sigma' in  datacolname]):
            titles = 's11,s22,s33,s23,s13,s12'.split(',')
            main_title = 'stress_components_histogram'
        else:
            print('data name not recognized. Should contain either "strain"/"eps" or "stress"/"sigma"')
            return
          
        for i, (a,t) in enumerate(zip(ax, titles)):
            x = data_array[:,i]
            x_c = x[x != float('inf')]
            low, up = np.percentile(x_c, (percentile_cut[0],percentile_cut[1]))
            bins = np.linspace(low, up, nbins)
            h = a.hist(x_c, label=t, bins=bins, **kwargs)
            a.vlines(x=np.median(x_c), ymin=0, ymax=h[0].max(), colors='r', label='median')
            a.set_title(t)
            a.set_xlim(low,up)
            a.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
            a.legend(loc='upper left', fontsize=7)
                
        fig.tight_layout()
        fig.suptitle(f'{main_title} – {self.dsname}', y=1.0)
        if save:
            self.saveplot(fig, main_title)
        if out:
            return fig
            

    def get_ipf_orientations(self, phase, datacolname='U', ipf_directions = [(0,0,1)], ellipsoid=False, smooth = False, smooth_kernel_size = 3, smooth_threshold = 90):
        """
        IPF colour maps of phase `phase` for sample directions.

        Parameters
        ----------
        phase : str
            Phase name.
        datacolname : str
            Orientation column.
        ipf_directions : list of tuple or 'xyz'
            Sample directions (x, y, z); 'xyz' for the three axes.
        ellipsoid : bool
            Use orthorhombic (mmm) symmetry, e.g. for strain / stress eigenvectors.
        smooth : bool
            Smooth orientations first (orientation.local_orientation_smooth_orix).
        smooth_kernel_size, smooth_threshold :
            Smoothing kernel size and threshold (deg).

        Returns
        -------
        dict
            {direction: rgb map}.
        """

        assert phase in self.phases.pnames, 'phase name not recognized'
        
        #map grid
        ny, nx = self.grid.shape_yx
    
        # phase symmetry
        cs =  self.phases.get(phase)
        if ellipsoid:
            cell = np.array([1,1,1,90,90,90])
            uc = ImageD11.unitcell.unitcell(cell, symmetry=16)
            sym = oq.symmetry.D2h
        else:
            uc = ImageD11.unitcell.unitcell(cs.cell, cs.spg_no)
            sym = cs.orix_phase.point_group

        # get pixel orientation
        Umats = self.get(datacolname).copy()
        
        m_selec = (self.phase_ids == cs.phase_id) & (self.nindx > 0)  #  mask for unindexed / bad pixels
        
        if smooth:
            Umats_smooth = orientation.local_orientation_smooth_orix(Umats.reshape(ny,nx,3,3), sym, kernel_size=smooth_kernel_size,
                                                                     global_mask = m_selec.reshape(ny,nx), local_mask=None,
                                                                     threshold_deg=smooth_threshold)
            Umats = Umats_smooth.reshape(nx*ny,3,3)
        m_selec &= np.isfinite(Umats).all(axis=(1, 2))   # not indexed: U = NaN
        ori = uc.get_orix_orien_fast(Umats[m_selec])
       
        # get rgb map from ipf orientations
        if ipf_directions == 'xyz':
            rgb_maps = {
            'x': np.array([1, 0, 0]),
            'y': np.array([0, 1, 0]),
            'z': np.array([0, 0, 1])}
            
        else:
            rgb_maps = {tuple(axis): np.asarray(axis) for axis in ipf_directions}

        for key, axis in rgb_maps.items():
            rgb = np.zeros((len(m_selec), 3))   # non-selected pixels in black
            rgb[m_selec] = uc.get_ipf_colour_from_orix_orien(ori, axis=axis)
            rgb_maps[key] = rgb

        return rgb_maps
    
    
    def plot_ipf_orientation(self, phase, datacolname='U', alpha_scale=None, ipf_directions = [(0,0,1)], ellipsoid = False, show_color_key = True,
                             smooth=False, smooth_kernel_size = 3, smooth_threshold = 10,
                             show_gb=False, gb_res_fact=1, gb_color='w', save=False, hide_cbar=False, out=False, **kwargs):
        
        """
        Plot IPF orientation colour maps of phase `phase`.

        Parameters
        ----------
        phase : str
            Phase name.
        datacolname : str
            Orientation column.
        alpha_scale : str or callable, optional
            Transparency layer, scalar between 0 and 1.
        ipf_directions : list of tuple or 'xyz'
            Sample directions of the IPF colour key. Default z.
        ellipsoid : bool
            Use orthorhombic (mmm) symmetry, e.g. for strain / stress eigenvectors.
        show_color_key : bool
            Plot the colour key in a separate figure.
        smooth : bool
            Smooth orientations first.
        smooth_kernel_size, smooth_threshold :
            See orientation.local_orientation_smooth_orix.
        show_gb : bool
            Overlay grain boundaries.
        gb_res_fact, gb_color :
            See add_grain_boundaries.
        save : bool
            Save the figure.
        hide_cbar : bool
            Not used.
        out : bool
            Return the figure.
        **kwargs
            Passed to matplotlib.
        """
        
        #map grid
        nx, ny = self.grid.nx, self.grid.ny
        xb, yb = self.grid.xbins, self.grid.ybins
    
        # phase symmetry + color key
        cs =  self.phases.get(phase)
        if ellipsoid:
            sym = oq.symmetry.D2h
            ipf_key = opl.IPFColorKeyTSL(sym, direction=ovec.Vector3d.zvector())
        else:
            sym = cs.orix_phase.point_group.laue
            cs.get_ipfkey(direction = ovec.Vector3d.zvector())
            ipf_key = cs.ipfkey
        # get rgb maps
        rgb_maps = self.get_ipf_orientations(phase, datacolname, ipf_directions, ellipsoid, smooth, smooth_kernel_size, smooth_threshold)

        if alpha_scale is None:
            alpha = np.ones(self.xyi.shape)
        elif callable(alpha_scale):
            alpha = alpha_scale(self)
        else :
            alpha = self.get(alpha_scale)

        # Figure ---- Layout: max 3 columns ----
        n_maps = len(rgb_maps)
        n_cols = min(3, n_maps)
        n_rows = np.ceil( (n_maps)/n_cols).astype(int)

        fig, axes = pl.subplots(n_rows, n_cols, figsize=(5*n_cols,5*n_rows))
        #fig.patch.set_facecolor("black")
        if n_maps == 1:
            axes = np.array([axes])
            
        axes = axes.ravel()            

        for ax, (ipfdir, rgb) in zip(axes, rgb_maps.items()):
            ax.tick_params(left=False,bottom=False,labelleft=False,labelbottom=False)
            ax.set_facecolor("black")

            rgb = np.asarray(rgb)
            # Normalize if RGB is 0–255
            if rgb.dtype != float or rgb.max() > 1.0:
                rgb = rgb.astype(float) / 255.0

            rgba = np.column_stack((rgb,alpha))
            rgba[..., 3] = np.clip(alpha, 0, 1)

            im = ax.pcolormesh(xb, yb, self.grid.to_2d(rgba),
                               edgecolors='none',rasterized=True,
                               **kwargs)
            ax.set_aspect("equal")
            ax.set_title(f"{phase} IPF {str(ipfdir)}")
            
            if not hide_cbar:
                ax.add_artist(self.grid.scalebar())
            if show_gb:
             self.add_grain_boundaries(phase, ax=ax, resolution_factor = gb_res_fact, gb_color = gb_color) 

        # add color key
        if show_color_key:
            pl.matplotlib.rcParams.update({'font.size': 8})
            fig_key = pl.figure(figsize=(3,3))
            ax_key = fig_key.add_subplot(111, projection="ipf", symmetry=sym)
            ax_key.plot_ipf_color_key(ipf_key)
            #ipf_key.plot(ax_key)
            pl.matplotlib.rcParams.update({'font.size': 10})

        fig.suptitle(self.dsname, y=1.0)    
        fig.tight_layout()
        if save:
            self.saveplot(fig, f'{phase}_ipf_maps')
            if show_color_key:
                fname = os.path.basename(self.h5name).replace('.h5', f'_{phase}_ipfkey.svg')
                fig_key.savefig(fname)
        if out:
            return fig

    def saveplot(self, fig, title):
        """Save a figure as svg in XMAP_PLOTS next to the pixel map file."""
        savedir = os.path.join(os.path.dirname(self.h5name), 'XMAP_PLOTS')    # sub-folder to save plots: create it if does not exist
        os.makedirs(savedir, exist_ok=True)
        
        fname = os.path.basename(self.h5name).replace('.h5', f'_{title}.svg')
        fig.savefig('/'.join([savedir,fname]), format='svg', dpi=250)
        
        print(f'{title} saved to {savedir}')
        
        
    def add_grain_boundaries(self, pname, ax=None, resolution_factor=1, gb_color='k', **kwargs):
        """
        Overlay the grain boundaries of phase `pname` on an existing plot.

        Parameters
        ----------
        pname : str
            Phase name.
        ax : matplotlib Axes
            Axes to draw on.
        resolution_factor : int
            Upsampling of the boundary mask (thinner boundaries).
        gb_color : str
            Boundary colour.
        **kwargs
            Passed to matplotlib.
        """
        #  create new figure if no axis is entered
        if ax is None:
            fig = pl.figure(figsize=(6,6))
            ax = fig.add_subplot(111, aspect='equal')
            ax.set_axis_off()
        
        # compute grain boundaries if not already done
        if f'gb_{pname}' not in self.titles():
            print(f'no grain boundaries for phase {pname}.Computing them now, using the default orientation column (U) and angle threshold (10°)')
            self.calcGrains(pname, update_grain_ids=False) 
        
        # get 2D grain boundary mask, rescale it and skeletonize to get skinny boundaries
        # aliases
        nx, ny = self.grid.nx, self.grid.ny
        xb, yb = self.grid.xbins, self.grid.ybins
        # 2D masks
        gb2D = self.grid.to_2d(self.get(f'gb_{pname}'))
        gb2D_resized = skimage.transform.resize(gb2D, (resolution_factor*ny, resolution_factor*nx), order=0,
                                                anti_aliasing=False, preserve_range=True).astype(np.uint8)

        gb2D_skel = skimage.morphology.skeletonize(gb2D_resized)
        
        # define resized grid for the resized grain boundary mask
        # sub-pixel centres spanning the same area as the map pixels (centred on xb, yb). 2D arrays are (y, x)
        dx, dy = (xb[1] - xb[0]) / resolution_factor, (yb[1] - yb[0]) / resolution_factor
        xgb = np.linspace(xb.min() - (resolution_factor-1)*dx/2, xb.max() + (resolution_factor-1)*dx/2, gb2D_skel.shape[1])
        ygb = np.linspace(yb.min() - (resolution_factor-1)*dy/2, yb.max() + (resolution_factor-1)*dy/2, gb2D_skel.shape[0])
        
        # colormap for grain boundaries
        kwargs['vmin'] = 0.1
        if 'cmap' not in kwargs.keys():
            cmap = mcolors.ListedColormap([gb_color])
            cmap.set_under('none')
            kwargs['cmap'] = cmap
        ax.pcolormesh(xgb, ygb, gb2D_skel, rasterized=True, **kwargs)
            
            
    def save_to_hdf5(self, h5name=None, save_mode='minimal',  save_mode_grains_dict = 'minimal', debug=0):
        """
        Save the pixel map to hdf5.

        Parameters
        ----------
        h5name : str, optional
            Output file. Default: self.h5name.
        save_mode : {'minimal', 'full'}
            'minimal' skips columns computed from grains and strain / stress
            columns.
        save_mode_grains_dict : {'minimal', 'full'}
            'minimal' skips the hkl and etasigns grain attributes (large).
        debug : int
            Print details.
        """
        # save path
        if h5name is None:
            try:
                h5name = self.h5name
                h5name[0]
            except:
                print("please enter a path for the h5 file")
        
        with h5py.File(h5name, 'w') as f:
            
            f.attrs['h5path'] = h5name
            
            # 1 - Save grid ('grid' group)
            #############
            grid_group = f.create_group('grid')
            
            attr = 'pixel_size', 'pixel_unit', 'y0', 'bin0', 'dty_unit'
            for item in self.grid.__dict__.keys():
                if item in attr:
                    val = self.grid.__getattribute__(item)
                    if val is not None:   # hdf5 attributes cannot be None
                        grid_group.attrs[item] = val
                else:
                    data = self.grid.__getattribute__(item)
                    grid_group.create_dataset(item, data = data, dtype = int) 
            
            # 2 - Save phases ('phases' group)
            ##############
            phases_group = f.create_group('phases')
            for pname, pid in zip(self.phases.pnames, self.phases.pids):
                # create a new group for each phase
                phase = phases_group.create_group(pname)
                cs = self.phases.get(pname)
                phase.attrs.update({ 'pid':pid})
                phase.attrs.update({'cif_path':str(cs.cif_path)})
                try:
                    phase.create_dataset('cif_file', data=cs.cif_file, dtype=h5py.string_dtype())
                except:
                    print('error in saving cif file for phase', pname)
                
            # 3 - save grains
            ###############
            if save_mode_grains_dict == 'minimal':
                skip =  ['hkl', 'etasigns']
            else:
                skip = []
            save_grains_dict(self.grains.dict, h5name, skip = skip)

            # 4 - Save other data
            skip = ['grid', 'xi', 'yi', 'phases', 'pksind', 'h5name', 'dsname', 'grains']  # things to skip
            
            for item in self.__dict__.keys():
                if item in skip:
                    continue
                if save_mode == 'minimal' and any([s in item for s in ['_g','strain','stress','eps','sigma']]):
                    continue
                data = self.__getattribute__(item)
                if debug:
                    print(item) 
                f.create_dataset(item, data = data, dtype = type(data.flatten()[0]))

        print("Pixelmap saved to:", h5name)
        


#############################
def get_lambda_expression(func):
    """Body of a lambda as a string, without the object prefix (e.g. 'xmap.'). None if not found."""
    if callable(func):
        # Get the source code of the lambda function
        source = inspect.getsource(func).strip()
        # Extract the part after `lambda` parameters and the colon
        match = re.search(r'lambda\s+[\w\s,]*:\s*(.*)', source)
        if match:
            expression = match.group(1).strip()
            # Remove any object reference like 'xmap.' from the expression
            # This removes patterns like 'xmap.attr1' -> 'attr1'
            expression = re.sub(r'\b\w+\.', '', expression)
            return expression
    return None


def data_to_rgba(data, alpha=None, vmin=None, vmax=None, **kwargs):
    """Map 2D data to RGBA with the cmap / norm in kwargs (or vmin, vmax). Returns (rgba, cmap, norm)."""
    cmap = pl.get_cmap(kwargs.get("cmap", "viridis"))
    norm = kwargs.get("norm") or mcolors.Normalize(vmin=vmin, vmax=vmax)
    rgba = cmap(norm(np.asarray(data)))
    if alpha is not None:
        rgba[..., 3] = np.clip(alpha, 0, 1)
    return rgba, cmap, norm

def fixhandedness(ubi):
    """Return a right-handed UBI: the last row is negated if the determinant is negative."""
    try:
        np.linalg.det(ubi)
        if np.linalg.det(ubi) < 0:
            ubi[-1] = -ubi[-1]
        assert np.linalg.det( ubi ) > 0
        return ubi
    except:
        return ubi
        

# Save / load functions
##########################    
def load_from_hdf5(h5name, debug=0):
    """Load a pixel map (grid, phases, data columns, grains) from an hdf5 file."""
    with h5py.File(h5name, 'r') as f:
        # Load grid information 
        xbins  = f['grid/xbins'][()]
        ybins  = f['grid/ybins'][()]
        pxsize = f['grid'].attrs['pixel_size']
        pxunit = f['grid'].attrs['pixel_unit']
        grid_extra = {k: f['grid'].attrs[k] for k in ('y0', 'bin0', 'dty_unit') if k in f['grid'].attrs}

        # Load phases information : names ids, cif_path, cif_file (stored as list of strings)
        pnames, pids, cif_paths, cif_files = [], [], [], []
        for pname, phase in f['phases'].items():
            pid = phase.attrs['pid']
            cif_path = phase.attrs['cif_path']
            
            try:    
                cif_file_bytes = phase['cif_file'][()]
                cif_file = [c.decode('utf-8') for c in cif_file_bytes]   # strings encoded, need to be decoded
            except:
                cif_file = '_'
                
            pnames.append(pname)
            pids.append(pid)
            cif_paths.append(cif_path)
            cif_files.append(cif_file)
        
        if debug:
            print(f'cif paths {cif_paths} \n files {cif_files} \n pnames {pnames} \n pids {pids}')
            
        # Load grains
        if 'grains' in list(f.keys()):
            grainsdict = load_grains_dict(h5name)
        else:
            grainsdict = {}
    
        # Load other data
        skip = ['grid', 'phases', 'grains']
        data = {}
        for item in f.keys():
            if item in skip:
                continue
            data[item] = f[item][()]

    # Create a new Pixelmap object 
    pixelmap = Pixelmap(xbins, ybins, h5name=h5name)
    
    # update grid
    pixelmap.grid.pixel_size = pxsize
    pixelmap.grid.pixel_unit = pxunit
    for k, v in grid_extra.items():
        setattr(pixelmap.grid, k, v)

    # older maps: phase_id / grain_id columns, renamed phase_ids / grain_ids
    for old, new, dtype in (('phase_id', 'phase_ids', np.int8), ('grain_id', 'grain_ids', np.int16)):
        if old in data and new not in data:
            data[new] = data.pop(old).astype(dtype)
            print(f'{os.path.basename(h5name)}: old column {old} renamed {new}')
    
    # Add phases to Pixelmap
    for pname, pid, cpath, cfile in zip(pnames, pids, cif_paths, cif_files):
        if pname == "notIndexed":
            continue
        
        # if cif_path is valid, load crystal structure from there; otherwise, try to load it from saved cif file
        try:
            cs = crystal_structure.CS(pname,pid,cpath)
        except Exception as e:
            print(f'cif path for phase {pname} invalid. Loading from saved file')
            with tempfile.TemporaryDirectory() as tmpdir:   # private copy of the saved cif file
                tmpcif = os.path.join(tmpdir, f'{pname}.cif')
                crystal_structure.list_to_cif(cfile, tmpcif)
                cs = crystal_structure.CS(pname,pid,tmpcif)
            cs.cif_path = cpath   # keep the original path; the cif text is in cs.cif_file
    
        if cs is not None:
            pixelmap.phases.add_phase(pname, cs)
                
    # Add data
    for d in data.keys():
        pixelmap.add_data(data[d], d)
    # Add grainsdict
    pixelmap.grains.dict = grainsdict
    pixelmap.grains.gids = list(grainsdict.keys())
    pixelmap.grains.glist = list(grainsdict.values())

    return pixelmap




def save_grains_dict(grainsdict, h5name, skip = None, debug=0):
    """
    Save a grain dictionary to the 'grains' group of an hdf5 file.

    Array attributes are saved as datasets, scalars and strings as hdf5
    attributes.

    Parameters
    ----------
    grainsdict : dict
        {grain id: ImageD11.grain.grain}.
    h5name : str
        hdf5 file (opened in append mode; an existing 'grains' group is replaced).
    skip : list of str
        Grain attributes not saved.
    debug : int
        Print details.
    """
    
    with h5py.File( h5name, 'a') as hout:
        # Delete the existing 'grains' group if it already exists
        if 'grains' in hout:
            del hout['grains']
            
        grains_grp = hout.create_group('grains')

        for i,g in grainsdict.items():
            gr = grains_grp.create_group(str(i))    
            gprops = [p for p in list(g.__dict__.keys()) if not p.startswith('_')]  # list grain properties, skip _U, _UB etc. (dependent)
            
            if debug:
                print(gprops)
            
            for p in gprops:
                if p in skip:
                    continue
                attr = g.__getattribute__(p)
                if attr is None:   # skip empty attributes
                    continue
                # find data type + shape
                if np.issubdtype(type(attr), np.integer):
                    dtype = 'int'
                    shape = None
                elif np.issubdtype(type(attr), np.floating):
                    dtype = 'float'
                    shape = None
                elif isinstance(attr, str):
                    dtype = str
                    shape = None
                else:
                    attr = np.array(attr)
                    shape = attr.shape
                    try:
                        dtype = type(attr.flatten()[0])
                    except:    # occurs if attr is empty
                        dtype = float
                
                if debug:
                    print(p,dtype)
                # save arrays as datasets and othr data as attributes
                if shape is not None: 
                    gr.create_dataset(p, data = attr, dtype = dtype) 
                else:
                    gr.attrs.update({ p : attr})


def load_grains_dict(h5name):
    """Load a grain dictionary {grain id: ImageD11.grain.grain} from an hdf5 file."""
    grainsdict = {}
    with h5py.File(h5name,'r') as f:
        if 'grains' in list(f.keys()):
            grains = f['grains']
        else:
            grains = f
            
        gids = list(grains.keys())
        gids.sort(key = lambda i: int(i))
        
        # loop through grain ids and load data
        for gi in gids:
            gr = grains[gi]
            # create grain from ubi
            try:
                g = ImageD11.grain.grain(gr['ubi'])
            except Exception as e:
                print(f'loading grain {gi} failed')
                continue
            # load other properties
            for prop, vals in gr.items():
                if prop == 'ubi':
                    continue
                ary = vals[()]
                setattr(g, prop, ary)
            # add grain attributes
            for attr, val_attr in gr.attrs.items():
                setattr(g, attr, val_attr)
                        
            # add grain to grainsdict
            grainsdict[int(gi)] = g
            
    return grainsdict
    
    
    
def create_from_dataset(ds, h5name = None, pixel_unit=None):
    """
    New pixel map with the grid of a dataset.

    Parameters
    ----------
    ds : ImageD11.sinograms.dataset.DataSet
        Dataset (gives ybinedges and ystep).
    h5name : str, optional
        Pixel map file. Default: <dsname>_xmap.h5 in the working directory.
    pixel_unit : str, optional
        Pixel unit, with pixel size ds.ystep. Default: um, pixel size
        ystep x friedel_pairs.guess_dty_unit_from_ds(ds) (x 1000 for diffty).

    Returns
    -------
    Pixelmap
    """
    
    # bins
    xb = yb = np.arange(len(ds.ybinedges))
    
    # initialize pixelmap
    if h5name is None:
        h5name = os.path.join(os.getcwd(), ds.dsname+'_xmap.h5')
    xmap = Pixelmap(xb, yb, h5name = h5name)
    
    # pixel size and unit
    if pixel_unit is not None:
        xmap.grid.pixel_size = ds.ystep
        xmap.grid.pixel_unit = pixel_unit
    
    else:
        # dty unit in micron from the dty motor name (ImageD11 table: dty -> 1, diffty -> 1000)
        xmap.grid.pixel_size = ds.ystep * friedel_pairs.guess_dty_unit_from_ds(ds)
        xmap.grid.pixel_unit = 'um'

    # sample coordinates: rotation axis (y0) at 0, see GRID.extent
    xmap.grid.dty_unit = xmap.grid.pixel_size / ds.ystep
    xmap.grid.bin0 = float(ds.ybinedges[0])
    xmap.grid.y0 = float(getattr(ds, 'y0', 0.0) or 0.0)

    return xmap
        
        
