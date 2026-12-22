"""
Sample map (SampleMap, formerly Pixelmap): data of a scanning 3DXRD sample on a 2D pixel grid.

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

    
       
# SampleMap Class
###########################################################################
###########################################################################

FORMAT_VERSION = '2'                                  # hdf5 layout, see SampleMap.save_to_hdf5
UBI_DERIVED = ('U', 'unitcell', 'B', 'UB', 'mt')      # computed from UBI on load, not saved
GRID_COLUMNS = ('xi', 'yi', 'xyi')                    # pixel indices, saved in the grid group


class SampleMap:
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

        # phase-specific data: {phase name: LAYER}, saved in TensorMap_<phase>
        self.layers = {}
        
        self.h5name = h5name
        self.dsname = os.path.basename(h5name).split('_x')[0] if h5name else None
    
    def __str__(self):
        return f"SampleMap:\n size: {self.grid.shape},\n phases: {self.phases.pnames},\n phase_ids: " +\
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
        SampleMap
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

        def extent(self):
            """
            Map extent [xmin, xmax, ymin, ymax] in pixel_unit (pixel edges), for imshow.

            Origin (0, 0) on the rotation axis: pixel i is centred at
            (bin0 - y0) * dty_unit + i * pixel_size. Maps without y0 / bin0 (older
            maps) are centred on the middle of the map.
            """
            px = self.pixel_size
            if self.y0 is not None and self.bin0 is not None and self.dty_unit is not None:
                off = (self.bin0 - self.y0) * self.dty_unit
                cx = cy = off
            else:
                cx = -0.5 * (self.xbins[0] + self.xbins[-1]) * px
                cy = -0.5 * (self.ybins[0] + self.ybins[-1]) * px
            return [cx + (self.xbins[0] - 0.5) * px, cx + (self.xbins[-1] + 0.5) * px,
                    cy + (self.ybins[0] - 0.5) * px, cy + (self.ybins[-1] + 0.5) * px]

        def unit_label(self):
            """Pixel unit for plot labels (um -> \u00b5m)."""
            return '\u00b5m' if self.pixel_unit in ('um', 'micron') else self.pixel_unit
   
        def scalebar(self, dx=None):
            """matplotlib-scalebar ScaleBar for map plots. dx: size of one data unit (default pixel_size,
            for plots in pixel coordinates; 1 for plots in pixel_unit, as SampleMap.plot)."""
            scalebar =  ScaleBar(dx = self.pixel_size if dx is None else dx,
                                     units = self.pixel_unit,
                                     length_fraction=0.2,
                                     location = 'lower left',
                                     box_color = 'w',
                                     box_alpha = 0.5,
                                     color = 'k',
                                     scale_loc='top')
            return scalebar
        
    
    class LAYER:
        """
        Phase-specific data columns of one phase (phase mapping, indexing,
        strain, ...), flat (nx*ny, ...) like the main columns, plus attributes
        (attrs: thresholds, tolerances, ...). Saved in TensorMap_<phase>.
        """
        def __init__(self):
            self.cols = {}
            self.attrs = {}

        def __str__(self):
            return f"layer: columns {list(self.cols)}, attrs {self.attrs}"

        def __getattr__(self, name):
            cols = self.__dict__.get('cols', {})
            if name in cols:
                return cols[name]
            raise AttributeError(name)

        def titles(self):
            """Names of the data columns."""
            return list(self.cols)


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


    def add_layer_data(self, pname, data, datacolname, **attrs):
        """
        Add (or replace) phase-specific data column `datacolname` of phase `pname`.

        Parameters
        ----------
        pname : str
            Phase name (must be in self.phases).
        data : array
            Shape (nx*ny, ...) or (ny, nx, ...).
        datacolname : str
            Column name.
        **attrs
            Layer attributes to set (e.g. completeness_threshold=0.3).
        """
        assert pname in self.phases.pnames and pname != 'notIndexed', f'unknown phase {pname}'
        data = np.asarray(data)
        N = self.grid.nx * self.grid.ny
        if data.shape[:2] == self.grid.shape_yx:
            data = data.reshape(N, *data.shape[2:])
        assert len(data) == N
        layer = self.layers.setdefault(pname, self.LAYER())
        layer.cols[datacolname] = data
        layer.attrs.update(attrs)


    def get_layer_data(self, pname, datacolname):
        """Copy of phase-specific column `datacolname` of phase `pname`."""
        return self.layers[pname].cols[datacolname].copy()
        
        
        
    def rename_data(self, oldname, newname):
        """Copy data column `oldname` to `newname` and remove `oldname`."""
        data = self.__getattribute__(oldname)
        setattr(self, newname, data)
        delattr(self, oldname)
        
        
        
    def titles(self):
        """Names of the data columns."""
        return [t for t in self.__dict__.keys() if t not in ['grid', 'phases', 'grains', 'h5name','dsname', 'layers'] ]
        
    
    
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
        SampleMap
        """
        
        # make a copy of pixelmap
        xmap_p = self.copy()
        xmap_p.h5name = self.h5name.replace('.h5','_'+pname+'.h5')
        # select phase
        phase = xmap_p.phases.get(pname)
        pid = phase.phase_id
        
        # update columns
        for datacolname in self.__dict__.keys():
            if datacolname in ['grid', 'xyi', 'xi', 'yi', 'phases', 'h5name', 'grains', 'dsname', 'layers']:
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

                  
    # plotting helpers
    ###########################################################################
    def _new_axes(self, ax=None, figsize=None):
        """Return (fig, ax, standalone): new figure + axes if ax is None, else ax and its figure."""
        if ax is None:
            fig = pl.figure(figsize=figsize or (7, 6))
            ax = fig.add_subplot(111)
            return fig, ax, True
        return ax.figure, ax, False

    def _draw_map(self, ax, img, title=None, scalebar=True, overlay=False, **kwargs):
        """
        Draw a 2D (ny, nx) or (ny, nx, 3|4) map on ax with imshow.

        x right, y up (origin lower), as ImageD11 TensorMap.plot. Coordinates in
        pixel_unit, origin on the rotation axis (y0). The image is rasterized; axes,
        labels and colour bars stay vector graphics in svg / pdf.

        scalebar True: scale bar, x / y labels without ticks. False: axes with
        ticks and tick labels, no scale bar. overlay True: only draw the image
        (layer over an existing map, axes untouched).
        """
        kwargs.setdefault('interpolation', 'nearest')
        im = ax.imshow(img, origin='lower', extent=self.grid.extent(), **kwargs)
        im.set_rasterized(True)
        if overlay:
            return im
        ax.set_aspect('equal')
        u = self.grid.unit_label()
        if scalebar:
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlabel('x'); ax.set_ylabel('y')
            ax.add_artist(self.grid.scalebar(dx=1))
        else:
            ax.set_xlabel(f'x ({u})'); ax.set_ylabel(f'y ({u})')
        if title is not None:
            ax.set_title(title)
        return im

    @staticmethod
    def _add_colorbar(ax, mappable, label=None, ticks=None, ticklabels=None):
        """Vertical colour bar next to ax (rasterized), scientific notation for small / large values."""
        cbar = pl.colorbar(mappable, ax=ax, orientation='vertical', pad=0.04, shrink=0.75,
                           label=label, ticks=ticks)
        if ticklabels is not None:
            cbar.ax.set_yticklabels(ticklabels)
        else:
            try:
                cbar.formatter.set_powerlimits((-1, 1))
            except AttributeError:
                pass
        cbar.ax.set_rasterized(True)
        ax.figure.cbar = cbar
        return cbar

    def phase_cmap(self, cmap=None):
        """
        Categorical colour map + norm for phase_ids maps.

        Parameters
        ----------
        cmap : str or Colormap, optional
            Custom colour map, sampled once per phase. Default: the colour of each
            phase crystal structure (cs.color), or tab10 if a phase has none.

        Returns
        -------
        cmap, norm, pids, pnames
        """
        pids, pnames = list(self.phases.pids), list(self.phases.pnames)
        if cmap is not None:
            cm = pl.get_cmap(cmap) if isinstance(cmap, str) else cmap
            colors = [cm(i % cm.N) if cm.N < 256 else cm(i / max(len(pids) - 1, 1)) for i in range(len(pids))]
        else:
            colors = [getattr(self.phases.get(p), 'color', None) for p in pnames]
            if any(c is None for c in colors):
                colors = [pl.cm.tab10.colors[i % 10] for i in range(len(pids))]
        bounds = np.concatenate([np.asarray(pids) - 0.5, [pids[-1] + 0.5]])
        return mcolors.ListedColormap(colors), mcolors.BoundaryNorm(bounds, len(pids)), pids, pnames

    # plots
    ###########################################################################
    def plot(self, prop, alpha_scale=None, bad_px_mask = None, phase=None, label=None, dim=0,
             autoscale=False, hist_tails_cut = [2,98], smooth=False, mf_size=1,
             show_gb=False, gb_res_fact = 1, gb_color='k', bad_px_color='grey',
             save=False, hide_cbar=False, out=False, ax=None, figsize=None,
             scalebar=True, **kwargs):
        """
        Colour map of a data column.

        Plotted with imshow, x right and y up (same orientation as ImageD11
        TensorMap.plot), axes in pixel_unit with the origin at the map centre.
        phase_ids maps use a categorical colour map (see phase_cmap).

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
            Show only this phase. Needed for grain boundaries. If the phase
            layer has a column `prop`, that column is plotted (all its pixels).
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
            Draw into these axes (used by plot_maps).
        figsize : tuple, optional
            Figure size.
        scalebar : bool
            True: scale bar, x / y labels without ticks. False: axes with ticks
            in pixel_unit (origin on the rotation axis), no scale bar.
        **kwargs
            Passed to imshow (cmap, norm, vmin, vmax, ...).
        """
        # define data to plot
        if callable(prop):
            data = prop(self).copy()
            if label is None:
                label = get_lambda_expression(prop)
        elif phase is not None and phase in self.layers and prop in self.layers[phase].cols:
            data = self.get_layer_data(phase, prop)   # phase-specific column: all its pixels
            if label is None:
                label = prop
        else:
            data = self.get(prop).copy()
            if label is None:
                label = prop
        is_phase_map = (not callable(prop)) and prop in ('phase_ids', 'phase_id')
        from_layer = (not callable(prop)) and phase is not None and phase in self.layers and prop in self.layers[phase].cols

        # phase selection (main columns: pixels of this dominant phase)
        if phase is not None and not from_layer:
            pm = self.get_phase_mask(phase)
            unassigned = data[self.phase_ids == -1]
            if len(unassigned):
                default_val = unassigned[0]
            else:
                default_val = np.nan if np.issubdtype(data.dtype, np.floating) else -1
            data[~pm] = default_val

        # select component, reshape to (ny, nx)
        title = f'{label}'
        if data.ndim > 1:
            data = data[:, dim]
            title = f'{label}_{dim}'
        data2D = self.grid.to_2d(data)
        if smooth:
            data2D = ndi.median_filter(data2D, size=mf_size)

        # colour scale
        if is_phase_map:
            cmap, norm, pids, pnames = self.phase_cmap(kwargs.pop('cmap', None))
            kwargs.update(cmap=cmap, norm=norm)
            kwargs.pop('vmin', None); kwargs.pop('vmax', None)
        elif autoscale:
            m = np.isfinite(data) & (data != 0) & (data != -1)
            if m.any():
                kwargs['vmin'], kwargs['vmax'] = np.percentile(data[m], hist_tails_cut)

        fig, ax, standalone = self._new_axes(ax, figsize)

        # transparency: draw as rgba
        if alpha_scale is not None:
            alpha = alpha_scale(self) if callable(alpha_scale) else self.get(alpha_scale)
            rgba, cmap, norm = data_to_rgba(data2D, alpha=self.grid.to_2d(alpha), **kwargs)
            plot_kwargs = {k: v for k, v in kwargs.items() if k not in ('cmap', 'norm', 'vmin', 'vmax')}
            self._draw_map(ax, rgba, title, scalebar=scalebar, **plot_kwargs)
            mappable = pl.cm.ScalarMappable(norm=norm, cmap=cmap)
        else:
            mappable = self._draw_map(ax, data2D, title, scalebar=scalebar, **kwargs)

        # bad px mask
        if bad_px_mask is not None:
            if callable(bad_px_mask):
                bad_px_mask = bad_px_mask(self)
            bad_px_mask = np.array(bad_px_mask, dtype=bool)
            if phase is not None and not from_layer:
                bad_px_mask[~pm] = False
            self._draw_map(ax, self.grid.to_2d(bad_px_mask).astype(float), overlay=True,
                           cmap=mcolors.ListedColormap(['none', bad_px_color]), vmin=0, vmax=1)
        # grain boundaries
        if show_gb:
            assert phase is not None, "you need to select a phase to show grain boundaries"
            self.add_grain_boundaries(phase, ax=ax, resolution_factor=gb_res_fact, gb_color=gb_color)
        # colorbar
        if not hide_cbar:
            if is_phase_map:
                self._add_colorbar(ax, mappable, ticks=pids, ticklabels=pnames)
            else:
                self._add_colorbar(ax, mappable, label=label)

        if standalone:
            fig.suptitle(self.dsname)
            if save:
                self.saveplot(fig, title)
        if out:
            return fig, ax, mappable


    def plot_maps(self, props, phases=None, ncols=3, autoscale=True, panel_size=4.5, save=False, **kwargs):
        """
        Several maps in one figure, one panel per data column and / or per phase.

        Parameters
        ----------
        props : str, callable or list
            Data column(s) to plot, as in plot.
        phases : str or list of str, optional
            Phase(s). One prop and several phases: one panel per phase, e.g.
            plot_maps('indx_completeness', ['quartz', 'biotite']). Several props
            and several phases: one row per prop, one column per phase.
        ncols : int
            Number of columns (when only props or only phases vary).
        autoscale : bool
            Colour scale of each panel from its own distribution (see plot).
        panel_size : float
            Size of one panel (inches).
        save : bool
            Save the figure.
        **kwargs
            Passed to plot for every panel (cmap, show_gb, smooth, ...).

        Returns
        -------
        matplotlib Figure
        """
        props = props if isinstance(props, (list, tuple)) else [props]
        phases = phases if isinstance(phases, (list, tuple)) else [phases]
        panels = [(pr, ph) for pr in props for ph in phases]
        if len(props) > 1 and len(phases) > 1:
            nrows, ncols = len(props), len(phases)
        else:
            ncols = min(ncols, len(panels))
            nrows = int(np.ceil(len(panels) / ncols))

        fig, axes = pl.subplots(nrows, ncols, figsize=(panel_size * ncols * 1.15, panel_size * nrows),
                                squeeze=False, layout='constrained')
        axes = axes.ravel()
        for a, (pr, ph) in zip(axes, panels):
            self.plot(pr, phase=ph, ax=a, autoscale=autoscale, **kwargs)
            if ph is not None:
                a.set_title(f'{a.get_title()} - {ph}')
        for a in axes[len(panels):]:
            a.set_visible(False)

        fig.suptitle(self.dsname)
        if save:
            name = '_'.join([p if isinstance(p, str) else 'func' for p in props] + [p for p in phases if p])
            self.saveplot(fig, f'maps_{name}')
        return fig


    def plot_strain_stress(self, datacolname, phase=None, autoscale=True, hist_tails_cut = [2,98], show_gb=False,
                          gb_res_fact=1, gb_color='k', save=False, hide_cbar=False, smooth=False, mf_size=1, out=False,
                          scalebar=True, **kwargs):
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
            Colour scale from the distribution of each component, centred on its median.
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
        scalebar : bool
            See plot.
        **kwargs
            Passed to imshow.
        """
        data_array = self.get(datacolname)

        if phase is not None:
            mask = self.get_phase_mask(phase).copy()
            data_array[~mask] = np.inf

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

        fig, ax = pl.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True, layout='constrained')
        ax = ax.ravel()

        # loop through strain / stress components and plot them in map
        for i, (a, t) in enumerate(zip(ax, titles)):
            x = self.grid.to_2d(data_array[:, i])
            if smooth:
                x = ndi.median_filter(x, size=mf_size)
            xc = data_array[:, i]
            x_u = np.unique(xc[np.isfinite(xc)])  # unique values: distribution across grains

            kw = dict(kwargs)
            if autoscale and len(x_u):
                low, up = np.percentile(x_u, hist_tails_cut)
                med = np.median(x_u)
                kw['norm'] = mcolors.CenteredNorm(vcenter=med, halfrange=max(up - med, med - low))
            im = self._draw_map(a, x, t, scalebar=scalebar, **kw)
            if i % 3:   # shared axes: labels on the outer panels only
                a.set_ylabel('')
            if i < 3:
                a.set_xlabel('')

            if show_gb:
                assert phase is not None, "you need to select a phase to show grain boundaries"
                self.add_grain_boundaries(phase, ax=a, resolution_factor=gb_res_fact, gb_color=gb_color)
            if not hide_cbar:
                self._add_colorbar(a, im)

        fig.suptitle(f'{main_title} - {self.dsname}')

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
                             show_gb=False, gb_res_fact=1, gb_color='w', save=False, hide_cbar=False, out=False,
                             scalebar=True, **kwargs):
        """
        Plot IPF orientation colour maps of phase `phase` (orix colours, see get_ipf_orientations).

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
            Not used (no colour bar; see show_color_key).
        out : bool
            Return the figure.
        scalebar : bool
            See plot.
        **kwargs
            Passed to imshow.
        """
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
        n_rows = int(np.ceil(n_maps / n_cols))
        fig, axes = pl.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows), squeeze=False, layout='constrained')
        axes = axes.ravel()

        for ax, (ipfdir, rgb) in zip(axes, rgb_maps.items()):
            rgb = np.asarray(rgb, dtype=float)
            if rgb.max() > 1.0:   # 0-255 colours
                rgb = rgb / 255.0
            rgba = np.column_stack((rgb, np.clip(alpha, 0, 1)))
            ax.set_facecolor('black')   # transparent pixels on black
            self._draw_map(ax, self.grid.to_2d(rgba), f"{phase} IPF {str(ipfdir)}",
                           scalebar=scalebar, **kwargs)
            if show_gb:
                self.add_grain_boundaries(phase, ax=ax, resolution_factor = gb_res_fact, gb_color = gb_color)
        for ax in axes[n_maps:]:
            ax.set_visible(False)

        # add color key
        if show_color_key:
            with pl.rc_context({'font.size': 8}):
                fig_key = pl.figure(figsize=(3,3))
                ax_key = fig_key.add_subplot(111, projection="ipf", symmetry=sym)
                ax_key.plot_ipf_color_key(ipf_key)

        fig.suptitle(self.dsname)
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
            Axes to draw on. Default: new figure.
        resolution_factor : int
            Upsampling of the boundary mask (thinner boundaries).
        gb_color : str
            Boundary colour.
        **kwargs
            Passed to imshow.
        """
        if ax is None:
            fig, ax, _ = self._new_axes()

        # compute grain boundaries if not already done
        if f'gb_{pname}' not in self.titles():
            print(f'no grain boundaries for phase {pname}.Computing them now, using the default orientation column (U) and angle threshold (10°)')
            self.calcGrains(pname, update_grain_ids=False)

        # 2D mask, upsampled and skeletonized to get thin boundaries. Same extent as the map.
        ny, nx = self.grid.shape_yx
        gb2D = self.grid.to_2d(self.get(f'gb_{pname}'))
        gb2D_resized = skimage.transform.resize(gb2D, (resolution_factor*ny, resolution_factor*nx), order=0,
                                                anti_aliasing=False, preserve_range=True).astype(np.uint8)
        gb2D_skel = skimage.morphology.skeletonize(gb2D_resized).astype(float)
        gb2D_skel[gb2D_skel == 0] = np.nan   # transparent

        if 'cmap' not in kwargs:
            kwargs['cmap'] = mcolors.ListedColormap([gb_color])
        self._draw_map(ax, gb2D_skel, overlay=True, **kwargs)


    def save_to_hdf5(self, h5name=None, save_mode='minimal',  save_mode_grains_dict = 'minimal', debug=0):
        """
        Save the sample map to hdf5 (format 2, see FORMAT_VERSION).

        Layout:
        - TensorMap_main: data columns as ImageD11 TensorMap maps (1, ny, nx, ...),
          readable with ImageD11 TensorMap.from_h5. Columns derived from UBI
          (U, unitcell) and the pixel indices are not saved.
        - grid: xbins, ybins, xi, yi, xyi as (ny, nx) maps; pixel_size,
          pixel_unit, y0, bin0, dty_unit as attributes.
        - TensorMap_<phase>: phase-specific columns (self.layers), layer attrs
          as group attributes.
        - phases/<name>: phase_id, cif_path (attributes), cif_file, rings
          (ring table, if the phase has one).
        - grains: one row per grain (see save_grains_table).

        Parameters
        ----------
        h5name : str, optional
            Output file (overwritten). Default: self.h5name.
        save_mode : {'minimal', 'full'}
            'minimal' skips columns computed from grains and strain / stress
            columns.
        save_mode_grains_dict : {'minimal', 'full'}
            'minimal' skips the hkl and etasigns grain attributes (large).
        debug : int
            Print details.
        """
        if h5name is None:
            h5name = self.h5name
        if not h5name:
            raise ValueError("please enter a path for the h5 file")
        if os.path.exists(h5name):
            os.remove(h5name)

        # 1 - data columns -> TensorMap_main
        N = len(self.xyi)
        maps = {}
        for item in self.titles():
            if item in UBI_DERIVED or item in GRID_COLUMNS:
                continue
            if save_mode == 'minimal' and any([s in item for s in ['_g','strain','stress','eps','sigma']]):
                continue
            data = self.get(item)
            if not (isinstance(data, np.ndarray) and data.ndim >= 1 and data.shape[0] == N):
                continue
            if debug:
                print(item, data.shape, data.dtype)
            maps[item] = self.grid.to_2d(data)[np.newaxis]
        phases_i = {cs.phase_id: cs.to_ImageD11_unitcell() for cs in self.phases.as_dict().values()}
        steps = [self.grid.pixel_size] * 3
        tensor_map.TensorMap(maps=maps, phases=phases_i, steps=steps).to_h5(h5name, h5group='TensorMap_main')
        # phase-specific columns -> TensorMap_<phase>
        for pname, layer in self.layers.items():
            if not layer.cols:
                continue
            pid = self.phases.get(pname).phase_id
            lmaps = {k: self.grid.to_2d(v)[np.newaxis] for k, v in layer.cols.items()}
            tensor_map.TensorMap(maps=lmaps, phases={pid: phases_i[pid]}, steps=steps).to_h5(
                h5name, h5group=f'TensorMap_{pname}')

        with h5py.File(h5name, 'a') as f:
            for pname, layer in self.layers.items():
                if layer.cols:
                    f[f'TensorMap_{pname}'].attrs['phase'] = pname
                    f[f'TensorMap_{pname}'].attrs.update(layer.attrs)
            f.attrs['format_version'] = FORMAT_VERSION
            f.attrs['h5path'] = h5name
            if self.dsname is not None:
                f.attrs['dsname'] = self.dsname

            # 2 - grid
            g = self.grid
            grid_group = f.create_group('grid')
            for item in ('pixel_size', 'pixel_unit', 'y0', 'bin0', 'dty_unit', 'nx', 'ny'):
                val = getattr(g, item, None)
                if val is not None:   # hdf5 attributes cannot be None
                    grid_group.attrs[item] = val
            grid_group.create_dataset('xbins', data=np.asarray(g.xbins, dtype=np.int32))
            grid_group.create_dataset('ybins', data=np.asarray(g.ybins, dtype=np.int32))
            for item, dt in (('xi', np.int16), ('yi', np.int16), ('xyi', np.int32)):
                grid_group.create_dataset(item, data=g.to_2d(self.get(item)).astype(dt), compression='gzip')

            # 3 - phases
            phases_group = f.create_group('phases')
            for pname, cs in self.phases.as_dict().items():
                phase = phases_group.create_group(pname)
                phase.attrs['phase_id'] = cs.phase_id
                phase.attrs['cif_path'] = str(cs.cif_path)
                try:
                    phase.create_dataset('cif_file', data=cs.cif_file, dtype=h5py.string_dtype())
                except Exception:
                    print('error in saving cif file for phase', pname)
                if getattr(cs, 'rings', None) is not None and hasattr(cs, 'rings_to_hdf'):
                    cs.rings_to_hdf(phase.create_group('rings'))   # ring table + selection

            # 4 - grains
            skip = ['hkl', 'etasigns'] if save_mode_grains_dict == 'minimal' else []
            save_grains_table(self.grains.dict, f.create_group('grains'), skip=skip)

        print(f"{type(self).__name__} saved to:", h5name)


#############################
Pixelmap = SampleMap   # old name, kept for older notebooks and scripts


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
    """
    Load a sample map from an hdf5 file.

    Reads format 2 (TensorMap_main, grid, phases, grains; see
    SampleMap.save_to_hdf5) and older files (flat columns), which are converted
    in memory: old column names renamed, UBI = 0 (not indexed) set to NaN.
    U and unitcell are computed from UBI.
    """
    with h5py.File(h5name, 'r') as f:
        version = f.attrs.get('format_version', None)
    if version is None:
        return _load_v1(h5name, debug=debug)
    return _load_v2(h5name, debug=debug)


def _new_map_with_phases(h5name, xbins, ybins, grid_attrs, phase_info, debug=0):
    """SampleMap with its grid and phases. phase_info: list of (pname, pid, cif_path, cif_file lines)."""
    pixelmap = SampleMap(xbins, ybins, h5name=h5name)
    for k, v in grid_attrs.items():
        setattr(pixelmap.grid, k, v)

    for pname, pid, cpath, cfile in phase_info:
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
    return pixelmap


def _read_phase_info(phases_group, pid_attr):
    """[(pname, pid, cif_path, cif_file lines)] from an hdf5 'phases' group."""
    info = []
    for pname, phase in phases_group.items():
        try:
            cif_file = [c.decode('utf-8') for c in phase['cif_file'][()]]   # strings encoded, need to be decoded
        except Exception:
            cif_file = '_'
        info.append((pname, phase.attrs[pid_attr], phase.attrs['cif_path'], cif_file))
    return info


def _add_ubi_derived(pixelmap):
    """Columns U and unitcell from UBI (TensorMap, same as ImageD11.grain); NaN where UBI is NaN."""
    if 'UBI' not in pixelmap.titles():
        return
    tmap = tensor_map.TensorMap(maps={'UBI': pixelmap.grid.to_2d(pixelmap.UBI)[np.newaxis]})
    pixelmap.add_data(tmap.U[0].reshape(-1, 3, 3), 'U')
    pixelmap.add_data(tmap.unitcell[0].reshape(-1, 6), 'unitcell')


def _load_v2(h5name, debug=0):
    """Load a format 2 file (see SampleMap.save_to_hdf5)."""
    with h5py.File(h5name, 'r') as f:
        gg = f['grid']
        xbins, ybins = gg['xbins'][()], gg['ybins'][()]
        grid_attrs = {k: gg.attrs[k] for k in ('pixel_size', 'pixel_unit', 'y0', 'bin0', 'dty_unit') if k in gg.attrs}
        phase_info = _read_phase_info(f['phases'], 'phase_id') if 'phases' in f else []
        grainsdict = load_grains_table(f['grains']) if 'grains' in f else {}
        dsname = f.attrs.get('dsname', None)

    pixelmap = _new_map_with_phases(h5name, xbins, ybins, grid_attrs, phase_info, debug=debug)
    if dsname is not None:
        pixelmap.dsname = dsname
    with h5py.File(h5name, 'r') as f:
        layer_groups = [k for k in f.keys() if k.startswith('TensorMap_') and k != 'TensorMap_main']
        layer_attrs = {k: dict(f[k].attrs) for k in layer_groups}
        for pname in pixelmap.phases.as_dict():
            cs = pixelmap.phases.get(pname)
            if f'phases/{pname}/rings' in f and hasattr(cs, 'rings_from_hdf'):
                cs.rings_from_hdf(f[f'phases/{pname}/rings'])
    N = len(pixelmap.xyi)
    for k in layer_groups:
        pname = layer_attrs[k].pop('phase', k[len('TensorMap_'):])
        if pname not in pixelmap.phases.pnames:
            print(f'{k}: phase {pname} not in phases, not loaded')
            continue
        lt = tensor_map.TensorMap.from_h5(h5name, h5group=k)
        for name in lt.keys():
            a = lt.maps[name][0]
            pixelmap.add_layer_data(pname, a.reshape(N, *a.shape[2:]), name)
        pixelmap.layers[pname].attrs.update(layer_attrs[k])
    tmap = tensor_map.TensorMap.from_h5(h5name, h5group='TensorMap_main')
    for name in tmap.keys():
        a = tmap.maps[name][0]
        pixelmap.add_data(a.reshape(N, *a.shape[2:]), name)
    _add_ubi_derived(pixelmap)

    pixelmap.grains.dict = grainsdict
    pixelmap.grains.gids = list(grainsdict.keys())
    pixelmap.grains.glist = list(grainsdict.values())
    return pixelmap


def _load_v1(h5name, debug=0):
    """Load an old file (format 1: flat columns at the file root) and convert it in memory."""
    with h5py.File(h5name, 'r') as f:
        # Load grid information
        xbins  = f['grid/xbins'][()]
        ybins  = f['grid/ybins'][()]
        grid_attrs = {k: f['grid'].attrs[k] for k in ('pixel_size', 'pixel_unit', 'y0', 'bin0', 'dty_unit')
                      if k in f['grid'].attrs}
        phase_info = _read_phase_info(f['phases'], 'pid')
        if debug:
            print(phase_info)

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

    pixelmap = _new_map_with_phases(h5name, xbins, ybins, grid_attrs, phase_info, debug=debug)

    # older maps: phase_id / grain_id columns, renamed phase_ids / grain_ids
    for old, new, dtype in (('phase_id', 'phase_ids', np.int8), ('grain_id', 'grain_ids', np.int16)):
        if old in data and new not in data:
            data[new] = data.pop(old).astype(dtype)
            print(f'{os.path.basename(h5name)}: old column {old} renamed {new}')
    # not indexed: UBI = NaN (UBI = 0 in older maps)
    if 'UBI' in data:
        zero = (data['UBI'] == 0).all(axis=(1, 2))
        if zero.any():
            data['UBI'][zero] = np.nan
            print(f'{os.path.basename(h5name)}: UBI = 0 set to NaN (not indexed) for {zero.sum()} pixels')

    # Add data
    for d in data.keys():
        pixelmap.add_data(data[d], d)
    _add_ubi_derived(pixelmap)
    # Add grainsdict
    pixelmap.grains.dict = grainsdict
    pixelmap.grains.gids = list(grainsdict.keys())
    pixelmap.grains.glist = list(grainsdict.values())

    return pixelmap


def convert_xmap(h5name, h5name_new=None):
    """
    Convert an old pixel map file to the current format (see SampleMap.save_to_hdf5).

    Parameters
    ----------
    h5name : str
        Old file (not modified).
    h5name_new : str, optional
        New file. Default: <h5name>_v2.h5.

    Returns
    -------
    SampleMap
    """
    xmap = load_from_hdf5(h5name)
    if h5name_new is None:
        h5name_new = h5name.replace('.h5', '_v2.h5')
    xmap.h5name = h5name_new
    xmap.save_to_hdf5(h5name_new, save_mode='full', save_mode_grains_dict='full')
    return xmap


def save_grains_table(grainsdict, group, skip=None):
    """
    Save a grain dictionary as one table in an hdf5 group: one dataset per grain
    attribute, one row per grain (grain_id gives the grain ids).

    Fixed-shape attributes are stacked (n_grains, ...); variable-length arrays
    (e.g. pxindx) are concatenated in <attr> with row limits in <attr>_offsets
    (n_grains + 1). Attributes missing in some grains are not saved.

    Parameters
    ----------
    grainsdict : dict
        {grain id: ImageD11.grain.grain}.
    group : h5py.Group
        Output group.
    skip : list of str
        Grain attributes not saved.
    """
    skip = skip or []
    gids = list(grainsdict.keys())
    glist = list(grainsdict.values())
    group.attrs['n_grains'] = len(gids)
    group.create_dataset('grain_id', data=np.asarray(gids, dtype=np.int32))
    if not glist:
        return
    props = set(p for g in glist for p in g.__dict__ if not p.startswith('_'))   # skip _U, _UB etc. (dependent)
    for p in sorted(props):
        if p in skip or p == 'gid':
            continue
        vals = [getattr(g, p, None) for g in glist]
        if any(v is None for v in vals):
            if not all(v is None for v in vals):
                print(f'grain attribute {p} missing in some grains: not saved')
            continue
        if all(isinstance(v, str) for v in vals):
            group.create_dataset(p, data=np.array(vals, dtype=object), dtype=h5py.string_dtype())
            continue
        arrs = [np.asarray(v) for v in vals]
        if len(set(a.shape for a in arrs)) == 1:
            group.create_dataset(p, data=np.stack(arrs), compression='gzip' if arrs[0].size > 1 else None)
        else:   # variable length
            flat = [a.reshape(len(a), -1) if a.ndim > 1 else a for a in arrs]
            group.create_dataset(p, data=np.concatenate(flat), compression='gzip')
            group.create_dataset(p + '_offsets', data=np.cumsum([0] + [len(a) for a in flat]).astype(np.int64))


def load_grains_table(group):
    """Grain dictionary {grain id: ImageD11.grain.grain} from a group written by save_grains_table."""
    gids = group['grain_id'][()]
    if len(gids) == 0:
        return {}
    cols = {}
    for name, ds in group.items():
        if name == 'grain_id' or name.endswith('_offsets'):
            continue
        vals = ds[()]
        if h5py.check_string_dtype(ds.dtype) is not None:
            vals = [v.decode('utf-8') if isinstance(v, bytes) else v for v in vals]
        if name + '_offsets' in group:
            off = group[name + '_offsets'][()]
            vals = [vals[off[i]:off[i + 1]] for i in range(len(gids))]
        cols[name] = vals
    grainsdict = {}
    for i, gi in enumerate(gids):
        g = ImageD11.grain.grain(cols['ubi'][i])
        g.gid = int(gi)
        for name, vals in cols.items():
            if name != 'ubi':
                setattr(g, name, vals[i])
        grainsdict[int(gi)] = g
    return grainsdict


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
    SampleMap
    """
    
    # bins
    xb = yb = np.arange(len(ds.ybinedges))
    
    # initialize pixelmap
    if h5name is None:
        h5name = os.path.join(os.getcwd(), ds.dsname+'_xmap.h5')
    xmap = SampleMap(xb, yb, h5name = h5name)
    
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
        
        
