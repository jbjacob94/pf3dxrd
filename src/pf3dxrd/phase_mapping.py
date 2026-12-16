"""
Phase mapping of polyphase scanning-3DXRD data on a 2D pixel grid.

Each pixel gets the phase, among a list of candidates given as cif files,
that matches most of its peak intensity. Peaks are first assigned to phase
masks by their distance to the simulated Bragg peaks of each phase.

Jacob et al. (2024), Exploiting Friedel pairs to interpret scanning 3DXRD
data from complex geological materials.
"""

import os, copy
from tqdm import tqdm
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import numpy as np, pylab as pl

import ImageD11.refinegrains, ImageD11.columnfile, ImageD11.parameters
from pf3dxrd import utils, peak_mapping


#======================================================================
#                      MAIN CLASS INTERFACE
# ======================================================================
class PhaseMapper:
    """
    Options, data and methods for pixel-by-pixel phase mapping.

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
        Peakfile with sx, sy (see friedel_pairs.update_geometry_fpairs).
    ds : ImageD11.sinograms.dataset.DataSet
        Dataset.
    xmap : pixelmap.Pixelmap
        Pixel map that receives the results.
    CS_list : list of crystal_structure.CS, optional
        Candidate phases.

    Notes
    -----
    Mapping parameters, set as attributes: minpks (50), min_confidence (0.1),
    min_completeness (0.1),
    kernel_size (1), ncpu (available CPUs - 1), chunksize (500). Per-phase
    minpks and min_completeness can be set as attributes of the phase CS.
    """
    # Init
    ##########################
    def __init__(self, cf, ds, xmap,  CS_list=None):
        
        # data
        self.peakfile = cf
        self.dataset = ds
        self.pixelmap = xmap
        self.npks = cf.nrows
        self.wl = self.peakfile.parameters.get('wavelength')
        self.sortkey = cf.sortedby
        self.check_peakfile()
        
        # phase structures
        self.phases = self.PHASES()
        if CS_list is not None:
            for cs in CS_list:
                self.phases.add_phase(cs.name, cs) 
        
        # mapping parameters
        self.minpks = 50
        self.min_confidence = 0.1
        self.min_completeness = 0.1   # used for phases without their own min_completeness
        self.kernel_size = 1
        self.ncpu = len(os.sched_getaffinity(os.getpid())) - 1
        self.chunksize = 500
        
        # results and stats
        self.res = {}
        self.stats_phase_masks = {}       # peak fraction in each phase masks, including non-assigned peaks and proportion of overlaps)
        self.stats_labeled_peaks = {}     # peak fraction for each phase after phase mapping
        
    def __str__(self):
        # Phase names (list of strings)
        if hasattr(self.phases, "pnames") and self.phases.pnames:
            phase_names = ", ".join(self.phases.pnames)
            n_phases = len(self.phases.pnames)
        else:
            phase_names = "None"
            n_phases = 0
        # Phase IDs (handle list / dict / scalar safely)
        pids = getattr(self.phases, "pids", None)

        return (
            "PhaseMapper\n"
            "-----------\n"
            f"Peaks to map      : {self.npks}\n"
            f"Number of phases : {n_phases:d}\n"
            f"Phase names      : [{phase_names}]\n"
            f"Phase IDs        : {pids}\n"
            f"Pixel grid       : {self.pixelmap.grid}\n"
            f"minpks           : {self.minpks}\n"
            f"min_confidence   : {self.min_confidence:.3f}\n"
            f"min_completeness : {self.min_completeness:.3f}\n"
            f"kernel_size      : {self.kernel_size}\n"
        )
    
    
    def get(self,prop):
        """Return attribute `prop`."""
        return self.__getattribute__(prop)
    
    
    def copy(self):
        """Return a deep copy."""
        return copy.deepcopy(self)
    
    
    def check_peakfile(self):
        """
        Check and prepare the peakfile.

        Requires sx, sy. Adds pixel labels (xi, yi, xyi) and norm_intensity
        (Lorentz-corrected intensity) if missing.
        """
        
        cf = self.peakfile
        
        assert all(['sx' in cf.titles, 'sy' in cf.titles]), 'peakfile has no coordinates in sample space. Please run friedel_pairs.update_geometry_fpairs'
        
        if 'xyi' not in self.peakfile.titles:
            print('no xyi column in peakfile. Adding pixel index...')
            peak_mapping.add_pixel_labels(cf, self.dataset)
        
        #print('sorting by two-theta...')
        #cf.sortby('tth')
        #self.sortkey = 'tth'
        if 'norm_intensity' not in cf.titles:
            print('rescaling intensity...')  
            lf = ImageD11.refinegrains.lf(cf.tth, cf.eta)  # lorentz factor for intensity scaling
            cf.addcolumn(cf.sum_intensity * lf, 'norm_intensity')
       
    
        
    # PHASE subclass
    ##########################
    class PHASES:
        """Candidate phases: one CS attribute per phase name, with pnames and pids lists sorted by phase id."""
        def __init__(self):
            self.pnames = []
            self.pids = []
           
        def __str__(self):
            return f"phases: {self.pnames}"
        
        def get(self,attr):
            """Return attribute `attr`."""
            return self.__getattribute__(attr)
            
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
                print(pname, ': There is already a phase with this name in self.phases. Will overwrite it.')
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
            
        
            
    
    # Methods
    ##########################################################################################
    ##########################################################################################
        
    def add_phases_from_pixelmap(self):
        """Add the phases defined in self.pixelmap (except 'notIndexed')."""
        for pname in self.pixelmap.phases.pnames:
            if pname == 'notIndexed':
                continue
            self.phases.add_phase(pname, self.pixelmap.phases.get(pname))
            
    
    def find_strongest_bragg_peaks(self, pname, min_tth=0, max_tth=25, Nmax = 30, Imin=0.1, prominence = 0.1, doplot=False):
        """
        Simulate the powder pattern of phase `pname` and find its strongest peaks.

        Parameters
        ----------
        pname : str
            Phase name.
        min_tth, max_tth : float
            Two-theta range (deg).
        Nmax : int
            Maximum number of peaks kept.
        Imin : float
            Minimum normalised intensity of a peak.
        prominence : float
            Minimum peak prominence.
        doplot : bool
            Plot the pattern with the selected peaks.

        See crystal_structure.CS.compute_powder_spec and find_strongest_peaks.
        """
        cs = self.phases.get(pname)
        cs.compute_powder_spec(self.wl, min_tth, max_tth, doplot=False)
        cs.find_strongest_peaks(Imin, Nmax, prominence, doplot=doplot)
        
        
    def find_strongest_bragg_peaks_all(self, min_tth=0, max_tth=25, Nmax = 30, Imin=0.1, prominence = 0.1, doplot=False):
        """Run find_strongest_bragg_peaks for all phases with the same parameters."""
        for pname in self.phases.pnames:
            self.find_strongest_bragg_peaks(pname, min_tth, max_tth, Nmax, Imin, prominence, doplot)
            
            
    def compute_phase_mask(self, pname, tth_max, tth_tol):
        """
        Peak mask of phase `pname`: peaks within tth_tol of one of its strongest Bragg peaks.

        Adds a bool column named `pname` to the peakfile and stores the selected
        peak fraction in stats_phase_masks.

        Parameters
        ----------
        pname : str
            Phase name (needs strong_peaks, see find_strongest_bragg_peaks).
        tth_max : float
            Bragg peaks above this two-theta are ignored.
        tth_tol : float
            Two-theta tolerance.
        """
        # select cs object  check Bragg peaks have been computed
        cs = self.phases.get(pname)
        assert hasattr(cs, 'strong_peaks'), 'No Bragg peaks found for this phase. Please run self.compute_phase_mask'
        
        # check peakfile is sorted by tth (required for select_tth_rings)
        mask = utils.select_tth_rings_fast(self.peakfile, cs.strong_peaks[0], tthcol='tth', tth_tol=tth_tol, tth_max=tth_max)
        #mask = utils.select_tth_rings(self.peakfile, cs.strong_peaks[0], tth_tol, tth_max)
        pks_frac = np.count_nonzero(mask) / self.npks
        
        print(f'pks fraction {cs.name}: {pks_frac:.4f}')  # prop of peaks assigned to this phase
        self.peakfile.addcolumn(mask, pname)
        self.stats_phase_masks[pname] = pks_frac
        #self.sortkey = 'tth'  # reset sortkey
        
    
    def compute_mask_overlaps(self):
        """Add peakfile columns 'overlap' (peak in more than one phase mask) and 'assigned' (in at least one)."""
        
        allphases = np.concatenate([self.peakfile.getcolumn(p) for p in self.phases.pnames])
        allphases = allphases.reshape(len(self.phases.pnames),self.npks)
        sum_allphases = np.sum(allphases, axis=0)
        
        self.peakfile.addcolumn(sum_allphases > 1, 'overlap')
        self.peakfile.addcolumn(sum_allphases > 0, 'assigned')

        print(f'Total pks fraction assigned: {np.count_nonzero(self.peakfile.assigned)/self.npks:.4f}')
        print(f'fraction overlapping: {np.count_nonzero(self.peakfile.overlap)/self.npks:.4f}')
            
    
    def compute_phase_mask_all(self, tth_max, tth_tol):
        """Run compute_phase_mask for all phases with the same tth_max and tth_tol, then compute_mask_overlaps."""
    
        for pname in self.phases.pnames:
            self.compute_phase_mask(pname, tth_max, tth_tol)
        print('\n================')
        self.compute_mask_overlaps()
    
    
    def get_ready_for_phase_labeling(self):
        """
        Check the inputs and initialise phase labelling.

        Checks that phases and their masks exist. Sorts the peakfile by xyi (as
        int), adds a phase_ids column (-1) and lists the pixels to label.
        """
        cf = self.peakfile
        phases = self.phases

        # CHECKS
        print('preliminary check...')
        if len(phases.pnames) == 0:
            raise ValueError("No phases in PhaseMapper.")
        missing = [p for p in phases.pnames if p not in cf.titles]
        if missing:
            raise ValueError(f"Some phase masks are missing from peakfile: {missing}")

        # INITS
        if cf.sortedby != 'xyi':
            print('sorting peakfile by xyi...')
            self.peakfile.sortby('xyi')
            self.sortkey = 'xyi'
        self.peakfile.xyi = self.peakfile.xyi.astype(int)  # convert to int type for faster search with np.searchsorted
        self.peakfile.addcolumn(np.full(self.npks, -1), 'phase_ids')
        self.xyi_uniq = np.unique(self.peakfile.xyi)
        self.xyi_uniq = self.xyi_uniq[self.xyi_uniq >= 0]   # xyi = -1: peaks not located (NaN sx / sy)

        _init_worker(self.peakfile, self.phases, self.kernel_size, self.minpks, self.min_confidence, self.min_completeness)
        
        print('Ready for phase labeling!')

    
    def best_phase_match(self, px):
        """Best phase match on pixel px, sequential version (see _best_phase_match_worker)."""
        return _best_phase_match_worker(px)  


    # Parallelization 
    # ----------------------------
    def _parallel_label_phase(self, ncpu=None, chunksize=None):
        """Label all pixels in parallel worker processes; results go to self.res."""
        if ncpu is None:
            ncpu = self.ncpu
        if chunksize is None:
            chunksize = self.chunksize

        ctx = multiprocessing.get_context("fork")

        with ProcessPoolExecutor(
            max_workers=ncpu,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(
                self.peakfile,
                self.phases,
                self.kernel_size,
                self.minpks,
                self.min_confidence,
                self.min_completeness
            ),
        ) as pool:
            for px, res in tqdm(
                pool.map(_func_wrapper, self.xyi_uniq.astype(int), chunksize=chunksize),
                total=len(self.xyi_uniq),
                desc="Mapping phases (parallel, fork)"
            ):
                self.res[px] = res

    def label_phase(self, parallelize=True, ncpu=None, chunksize=None):
        """
        Label the phase of every pixel; results go to self.res.

        Parameters
        ----------
        parallelize : bool
            Use worker processes.
        ncpu : int, optional
            Number of processes. Default self.ncpu.
        chunksize : int, optional
            Pixels per task. Default self.chunksize.
        """
        if parallelize:
            self._parallel_label_phase(ncpu, chunksize)
        else:
            _init_worker(self.peakfile, self.phases, self.kernel_size, self.minpks, self.min_confidence, self.min_completeness)  # needed to define _GLOBALS vars
            for px in tqdm(self.xyi_uniq, desc="Mapping phases (sequential)"):
                self.res[px] = self.best_phase_match(px)
    # ----------------------------
 
    
    def results_to_xmap(self):
        """
        Write the results to the pixel map and the peakfile.

        Adds pixel map columns phase_ids, Npks, phase_map_completeness,
        phase_map_uniqueness and phase_label_confidence, and sets phase_ids of the
        peaks of each labelled pixel.
        """
    
        # initialize new data columns
        xmap = self.pixelmap
        lx = xmap.xyi.shape
        dnames = 'phase_ids Npks phase_map_completeness phase_map_uniqueness phase_label_confidence'.split(' ')
        dshapes = [lx, lx, lx, lx, lx]
        initvals = [-1, 0, 0, 0, 0]
        dtypes = [np.int16, np.float64, np.float64, np.float64, np.float64]
        for n,shp,ival,dt in zip(dnames, dshapes, initvals, dtypes):
            ary = np.full(shp, ival, dt)               
            xmap.add_data(ary,n)

        # update xmap with results
        for i,col in enumerate(['phase_ids','phase_map_completeness', 'phase_map_uniqueness', 'phase_label_confidence']):
            dat = np.array([self.res[px][i] for px in self.xyi_uniq])
            xmap.update_pixels(col, dat, self.xyi_uniq)
            
        npks = np.array([len(self.res[px][4]) for px in self.xyi_uniq])
        xmap.update_pixels('Npks', npks, self.xyi_uniq)
        
        # loop through results, update xmap and phase label in peakfile
        self.peakfile.phase_ids = np.full(self.peakfile.nrows, -1)
        for i,px in enumerate(tqdm(self.xyi_uniq)):
            if npks[i] == 0:
                continue
            pks = self.res[px][4]
            self.peakfile.phase_ids[pks] = self.res[px][0]
    
        print(xmap) 
    
    
    def get_stats_raw_masks(self):
        """Print and store the peak and intensity fractions in each phase mask, 'overlap' and 'assigned'."""
        titles = self.phases.pnames+ ['overlap','assigned']
        stats_dict = {t:[] for t in titles}
    
        print('peak fractions in raw selection masks \n----------') 
        for t in titles:
            mask = self.peakfile.getcolumn(t)
            pks_frac = np.count_nonzero(mask) / self.npks
            print(f'{t}: {pks_frac:.4f}')  # prop of peaks assigned to this phase
            stats_dict[t].append(pks_frac)
    
        print('====================')
        print('fraction of total intensity in masks \n----------')
    
        sumItot = np.sum(self.peakfile.norm_intensity)
        for t in titles:
            mask = self.peakfile.getcolumn(t)
            Ints_frac = np.sum(self.peakfile.norm_intensity[mask]) / sumItot
            print(f'{t}: {Ints_frac:.4f}')  # prop of peaks assigned to this phase
            stats_dict[t].append(Ints_frac)
                           
        self.stats_phase_masks = stats_dict
        
        
    def get_stats_labeled_peaks(self):
        """Print and store the peak and intensity fractions of each phase after labelling."""
        titles = self.phases.pnames+ ['assigned']
        stats_dict = {t:[] for t in titles}
    
        print('fraction of labeled peaks \n----------') 
        for t in titles:
            if t == 'assigned':
                m = self.peakfile.phase_ids != -1
            else:
                pid = self.phases.pids[self.phases.pnames.index(t)]
                m = self.peakfile.phase_ids == pid

            pks_frac = np.count_nonzero(m) / self.npks
            print(f'{t}: {pks_frac:.4f}')  # prop of peaks assigned to this phase
            stats_dict[t].append(pks_frac)
    
        print('====================')
        print('fraction of total intensity \n----------')
    
        sumItot = np.sum(self.peakfile.norm_intensity)
        for t in titles:
            if t == 'assigned':
                m = self.peakfile.phase_ids != -1
            else:
                pid = self.phases.pids[self.phases.pnames.index(t)]
                m = self.peakfile.phase_ids == pid
                
            Ints_frac = np.sum(self.peakfile.norm_intensity[m]) / sumItot
            print(f'{t}: {Ints_frac:.4f}')  # prop of peaks assigned to this phase
            stats_dict[t].append(Ints_frac)
                           
        self.stats_labeled_peaks = stats_dict


    def plot_ds_histogram(self, minval=0, maxval=2, step_size = 0.001,
                            show_theoryds = True, mask=None):
            
        """
        Plot the d* histogram with the strongest Bragg peaks of each phase.

        Parameters
        ----------
        minval, maxval : float
            d* range.
        step_size : float
            Bin width.
        show_theoryds : bool
            Mark the strongest Bragg peaks of each phase.
        mask : ndarray of bool, optional
            Peak selection.
        """
            
            
        fig = pl.figure(figsize=(10,5))
            
        # tth plot
        h, b, _ = utils.compute_histogram(self.peakfile, datacol='ds', minval=minval, maxval=maxval, step_size=step_size, mask=mask,
                          weight_by_intensity = True, doplot=False, density=False)
            
        pl.plot(b, h, '-', lw=.8, label='d* histogram')
            
        # add theoretical Bragg peaks from stored phases
        if show_theoryds:
            colors = pl.matplotlib.cm.tab10.colors
            
            for i, pname in enumerate(self.phases.pnames):
                cs = self.phases.get(pname)
                wl = self.peakfile.parameters.get('wavelength')
                theory_tth = np.asarray(cs.strong_peaks[0])
                theory_ds = 2/wl * np.sin(np.deg2rad(theory_tth/2))
                pl.vlines(theory_ds, ymin=-0.1 * h.max(), ymax=0, colors = colors[i+2], label=cs.name)
                
        pl.legend(loc='upper left')
        pl.xlabel('d-star')
        pl.ylabel('probability density')
        pl.xlim(minval, maxval)
    
    
        
    def plot_tth_histogram(self, min_tth, max_tth, tth_step = 0.001,
                            show_theorytth = True,
                            mask=None):
            
        """
        Plot the two-theta histogram with the strongest Bragg peaks of each phase.

        Parameters
        ----------
        min_tth, max_tth : float
            Two-theta range.
        tth_step : float
            Bin width.
        show_theorytth : bool
            Mark the strongest Bragg peaks of each phase.
        mask : ndarray of bool, optional
            Peak selection.
        """
            
            
        fig = pl.figure(figsize=(10,5))
            
        # tth plot
        h, b, _ = utils.compute_histogram(self.peakfile, 'tth', minval=min_tth, maxval=max_tth,
                                          step_size=tth_step, mask=mask, density=True)
            
        pl.plot(b, h, '-', lw=.8, label='tth histogram')
            
        # add theoretical Bragg peaks from stored phases
        if show_theorytth:
            colors = pl.matplotlib.cm.tab10.colors
            
            for i, pname in enumerate(self.phases.pnames):
                cs = self.phases.get(pname)
                pl.vlines(cs.strong_peaks[0], ymin=-0.1 * h.max(), ymax=0, colors = colors[i+2], label=cs.name)
                
        pl.legend(loc='upper left')
        pl.xlabel('2-theta deg')
        pl.ylabel('probability density')
        pl.xlim(min_tth, max_tth)
        
        
    def plot_tth_eta(self, min_tth=0, max_tth=25,
                            show_theorytth = True,
                            phase_colors = None):
            
        """
        Plot eta against two-theta (at most about 5e5 random peaks).

        Parameters
        ----------
        min_tth, max_tth : float
            Two-theta range.
        show_theorytth : bool
            Mark the strongest Bragg peaks of each phase.
        phase_colors : {'from_mask', 'from_phase_ids', None}
            Colour peaks by phase mask, by final phase_ids, or not at all.
        """
        # sort peakfile by tth
        #if self.sortkey != 'tth':
        #    self.peakfile.sortby('tth')
        #    self.sortkey = 'tth'
         
        # limit number of peaks to plot to 1e6; Useful for large peakfiles
        p = min(5e5/self.peakfile.nrows,1)
        m = np.random.choice([True, False], self.peakfile.nrows, p = [p, 1-p])
        
        # plot
        fig = pl.figure(figsize=(10,5))    
        pl.xlim(min_tth, max_tth)
        pl.plot(self.peakfile.tth[m], self.peakfile.eta[m], ',', label = 'all peaks')
        
        colors = pl.matplotlib.cm.tab10.colors
        
        for i, pname in enumerate(self.phases.pnames):
            if phase_colors not in ['from_mask','from_phase_ids']:
                continue
            cs = self.phases.get(pname)
            color = colors[i+2]
            
            if phase_colors == 'from_mask':
                pm = self.peakfile.getcolumn(pname)
            elif phase_colors == 'from_phase_ids':
                pm = self.peakfile.phase_ids == cs.phase_id
            
            pl.plot(self.peakfile.tth[m*pm], self.peakfile.eta[m*pm], ',', color = color)
            
        # add theoretical Bragg peaks from stored phases
        if show_theorytth:
            for i, pname in enumerate(self.phases.pnames):
                cs = self.phases.get(pname)
                pl.vlines(cs.strong_peaks[0], -100,100, colors = colors[i+2], label=cs.name)
        
        pl.legend(loc='upper left')
        pl.xlim(min_tth, max_tth)
        pl.xlabel('2-theta deg')
        pl.ylabel('eta deg')
                   
# MULTIPROCESSING BACKEND
# --- Global variables for worker processes ---
_GLOBALS = {}

def _init_worker(peakfile, phases, kernel_size, minpks, min_confidence, min_completeness=0.1):
    """Store the peakfile, phases and mapping parameters in the worker process."""
    global _GLOBALS
    _GLOBALS["peakfile"] = peakfile
    _GLOBALS["phases"] = phases
    _GLOBALS["kernel_size"] = kernel_size
    _GLOBALS["minpks"] = minpks
    _GLOBALS["min_confidence"] = min_confidence
    _GLOBALS["min_completeness"] = min_completeness


def _best_phase_match_worker(px):
    """
    Best phase match on pixel px.

    The best phase is the one whose mask holds the most peak intensity on the
    pixel (or its kernel). See Jacob et al. 2024.

    Parameters
    ----------
    px : int
        Pixel index xyi.

    Returns
    -------
    pid : int
        Phase id of the best phase, -1 if none.
    completeness : float
        Fraction of the pixel intensity matched by the best phase (0 if none).
    uniqueness : float
        Fraction of that intensity matched by no other phase (0 if none).
    confidence : float
        Completeness x uniqueness, normalised to the number of phases.
    pksinds : ndarray
        Rows of the pixel peaks in the best phase mask (empty if none).
    """
    t0 = time.perf_counter()
    cf = _GLOBALS["peakfile"]
    phases = _GLOBALS["phases"]
    kernel_size = _GLOBALS["kernel_size"]
    global_minpks = _GLOBALS["minpks"]
    global_min_confidence = _GLOBALS["min_confidence"]
    global_min_completeness = _GLOBALS["min_completeness"]

    # Default output for px if no best match can be found
    default_output = -1, 0, 0, 0, []
    # aliases
    pnames = phases.pnames
    pids = phases.pids
    n = len(pnames)
    # custom minpks/min_completeness per phase: per-phase setup in crystal_structure obj.
    # use custom values if attribute is present in cs, otherwise stick to global values
    minpks = [phases.get(p).minpks
              if hasattr(phases.get(p), 'minpks') else global_minpks
              for p in phases.pnames
             ]
    min_completeness = [phases.get(p).min_completeness
                      if hasattr(phases.get(p), 'min_completeness') else global_min_completeness
                      for p in phases.pnames
                      ]
    
    # --- Peak selection ---
    s = peak_mapping.pks_from_px(cf.xyi, px, kernel_size=kernel_size)
    s_px = peak_mapping.pks_from_px(cf.xyi, px, kernel_size=1)
    
    if len(s) == 0:
        return default_output

    # --- Filter by minpks ---
    npk = np.array([np.count_nonzero(cf.getcolumn(p)[s]) for p in pnames])
    if max(npk) < global_minpks:
        return default_output

    # --- Compute intensities ---
    sum_I_ki = np.array([np.sum(cf.getcolumn(p)[s] * cf.norm_intensity[s]) for p in pnames])
    sum_I_ki_no_overlap = np.array([
        np.sum(cf.getcolumn(p)[s] * np.invert(cf.overlap[s]) * cf.norm_intensity[s]) for p in pnames
    ])
    sum_I_px = np.sum(cf.norm_intensity[s])

     # --- completeness and uniqueness scores ---
    with np.errstate(divide='ignore', invalid='ignore'):
        completeness = sum_I_ki / sum_I_px
        uniqueness = sum_I_ki_no_overlap / sum_I_ki

    # --- phase-specific minpks / compl threshold ---
    # discard any phase that does not pass these custom thresholds
    for i, c in enumerate(completeness):
        if (c < min_completeness[i]) or (npk[i] < minpks[i]):
            completeness[i] = np.nan
    
    # --- Handle NaNs ---
    if np.all(np.isnan(completeness)):
        return default_output

    # --- Find best phase ---
    best_i = np.nanargmax(completeness)
    pid = pids[best_i]
    c_best = completeness[best_i]
    u_best = uniqueness[best_i]
    
    # --- Confidence index ---
    if n == 1:
        conf_ind_best = c_best * u_best
    else:
        conf_ind_best = (1 / (n - 1)) * (n * c_best - 1) * u_best

    if conf_ind_best < global_min_confidence:
        return default_output

    # --- Collect peak indices ---
    pks = cf.getcolumn(pnames[pids.index(pid)])[s_px]
    pksinds = s_px[pks.astype(bool)]
    
    return pid, c_best, u_best, conf_ind_best, pksinds

def _func_wrapper(px):
    """Return (px, _best_phase_match_worker(px))."""
    return px, _best_phase_match_worker(px)
