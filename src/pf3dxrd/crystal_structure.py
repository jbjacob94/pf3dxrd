"""
Crystal structure (CS) class: phase information loaded from a cif file.

Wraps diffpy.structure, Dans_Diffraction and orix to give, for one phase, the
unit cell, space group, orix Phase, simulated powder pattern, strongest
diffraction peaks and elastic constants used by the rest of pf3dxrd.
"""

import os
import warnings
import numpy as np, pylab as pl
import scipy.spatial, scipy.signal
import copy

import diffpy.structure
import Dans_Diffraction as dif

from orix import plot as opl, crystal_map as ocm, vector as ovec
from ImageD11 import stress
import ImageD11.unitcell
import gemmi
import spglib



class CS:
    """
    Crystal structure of one phase, loaded from a cif file.

    Built on diffpy.structure (https://www.diffpy.org/diffpy.structure/),
    orix (https://orix.readthedocs.io/en/stable/) and Dans_Diffraction
    (https://pypi.org/project/Dans-Diffraction/).

    Parameters
    ----------
    name : str
        Phase name.
    pid : int, optional
        Phase id, unique to the phase (used as phase label in pixelmap and in
        ImageD11 columnfiles). -1 (default) means no phase.
    cif_path : str, optional
        Path to the cif file. If given, structure data are loaded from it.
    """
    
    def __init__(self, name, pid=-1, cif_path=None):
        self.name = name
        self.cif_path = cif_path
        self.cif_file = None
        self.phase_id = pid
        self.spg = None
        self.spg_no = None
        self.lattice_type = None
        self.cell = []
        self.str_dans = None
        self.str_diffpy = None
        self.orix_phase = None
        
        if pid < 0:
            self.color = 'k'
        else:
            self.color = pl.matplotlib.cm.tab10.colors[pid % 10]
        
        if self.cif_path is not None:
            self.add_data_from_cif(self.cif_path)
            self.cif_file = cif_to_list(self.cif_path)
            

    def __str__(self):
        return f"CS: {self.name}, phase_id: {self.phase_id}, spg: {self.spg}, spg_no: {self.spg_no}, lattice: {self.cell}"
    
    
    def get(self,prop):
        """Return attribute `prop`."""
        return self.__getattribute__(prop)
    
    
    def copy(self):
        """Return a deep copy of the CS."""
        return copy.deepcopy(self)

    def to_ImageD11_unitcell(self):
        """
        Return an ImageD11.unitcell.unitcell for this phase.

        Built from the space group number, so that ImageD11 applies the
        space-group absences. When the cif is in a non-standard setting (e.g. C-1,
        a centred cell of space group 2), the number alone gives the absences of
        the standard setting; the lattice letter is used instead, with a warning.
        """
        sym = getattr(self, 'symmetry', None)
        if sym is not None and not sym['standard_setting']:
            warnings.warn(f"{self.name}: non-standard setting, ImageD11 unit cell built with lattice "
                          f"letter {sym['centring']!r} (centring absences only)")
            return ImageD11.unitcell.unitcell(self.cell, sym['centring'], name=self.name)
        return ImageD11.unitcell.unitcell(self.cell, self.spg_no, name=self.name)
    
    
    class ElasticConstants:
        """
        Elastic constants cij of the stiffness tensor (Voigt notation).

        Parameters
        ----------
        symmetry : str
            Crystal symmetry, as used by ImageD11.stress.EpsSigSolver.
        unitcell : array_like
            Unit cell [a, b, c, alpha, beta, gamma].
        c11 ... c66 : float, optional
            Independent elastic constants. Leave the others as None.
        """
        def __init__(self,
                     symmetry = None,
                     unitcell = None,
                     c11=None,c12=None,c13=None,c14=None,c15=None,c16=None,
                     c22=None,c23=None,c24=None,c25=None,c26=None,
                     c33=None,c34=None,c35=None,c36=None,
                     c44=None,c45=None,c46=None,
                     c55=None,c56=None,
                     c66=None):
            self.symmetry = str(symmetry)
            self.unitcell = unitcell
            self.c11 = c11
            self.c12 = c12
            self.c13 = c13
            self.c14 = c14
            self.c15 = c15
            self.c16 = c16
            self.c22 = c22
            self.c23 = c23
            self.c24 = c24
            self.c25 = c25
            self.c26 = c26
            self.c33 = c33
            self.c34 = c34
            self.c35 = c35
            self.c36 = c36
            self.c44 = c44
            self.c45 = c45
            self.c46 = c46
            self.c55 = c55
            self.c56 = c56
            self.c66 = c66
            
        
        def get(self,attr):
            """Return attribute `attr`."""
            return self.__getattribute__(attr)
        
        def as_dict(self):
            """Return the elastic constants that are set (not None) as a dict {name: value}."""
            return {cij:self.get(cij) for cij in dir(self) if cij.startswith('c') and self.get(cij) is not None}
        
        
    # METHODS
    ##############
            
    def add_elastic_constants(self,
                             symmetry = None,  
                             c11=None,c12=None,c13=None,c14=None,c15=None,c16=None,
                             c22=None,c23=None,c24=None,c25=None,c26=None,
                             c33=None,c34=None,c35=None,c36=None,
                             c44=None,c45=None,c46=None,
                             c55=None,c56=None,
                             c66=None):
        
        """
        Store elastic constants in `self.elastic_pars` (a CS.ElasticConstants).

        Parameters
        ----------
        symmetry : str
            Crystal symmetry, as used by ImageD11.stress.EpsSigSolver.
        c11 ... c66 : float, optional
            Independent elastic constants. Leave the others as None.
        """
        self.elastic_pars = self.ElasticConstants(symmetry = symmetry,
                                                  unitcell = self.cell,
                                                  c11=c11,c12=c12,c13=c13,c14=c14,c15=c15,c16=c16,
                                                  c22=c22,c23=c23,c24=c24,c25=c25,c26=c26,
                                                  c33=c33,c34=c34,c35=c35,c36=c36,
                                                  c44=c44,c45=c45,c46=c46,
                                                  c55=c55,c56=c56,
                                                  c66=c66)
     
    
    
    def add_data_from_cif(self, cif_path):
        """
        Load structure data from a cif file.

        Parameters
        ----------
        cif_path : str
            Path to the cif file.

        Notes
        -----
        Sets or updates the attributes:

        - cif_path : path to the cif file
        - str_dans : Dans_Diffraction Crystal
        - str_diffpy : diffpy.structure Structure
        - orix_phase : orix Phase
        - spg : space group name
        - spg_no : space group number
        - lattice_type : Bravais lattice letter (P, I, F, R, ...)
        - cell : unit cell [a, b, c, alpha, beta, gamma]
        """
        
        assert os.path.exists(cif_path), 'incorrect path for crystal structure file'
        self.cif_path = cif_path
        
        # load with Dans_diffraction and diffpy.structure 
        # errors propagate: Pixelmap.load_from_hdf5 catches them and falls back to the cif copy saved in the h5 file
        self.str_dans = dif.Crystal(self.cif_path)
        self.str_diffpy = diffpy.structure.loadStructure(self.cif_path, fmt='cif')
    
        # symmetry info (space group nb + name) + unit cell
        self.spg = self.str_dans.Symmetry.spacegroup_name().split(' ')[0]
        try:
            self.spg_no = int(self.str_dans.Symmetry.spacegroup_number)
        except (TypeError, ValueError):
            self.spg_no = None

        self.lattice_type = self.str_dans.Symmetry.spacegroup_name()[0]

        # space group from the symmetry operators (spglib); warn if the cif header disagrees
        self.symmetry = check_cif_symmetry(self.cif_path, warn=True)
        if self.spg_no != self.symmetry['number']:
            self.spg_no = self.symmetry['number']   # missing or inconsistent number: the operators win (warned above)
        self.lattice_type = self.symmetry['centring']
        cell = self.str_dans.Cell
        self.cell = np.array([cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma])
        self.orix_phase = ocm.Phase(name=self.name, space_group=self.spg_no, structure=self.str_diffpy, color=self.color)  
        
   
    def to_EpsSigSolver(self):
        """
        Return a strain / stress solver for this phase.

        Uses the unit cell and the elastic constants in `self.elastic_pars`.

        Returns
        -------
        ImageD11.stress.EpsSigSolver
        """
        
        assert 'elastic_pars' in dir(self), 'No elastic constants found in CS!'
        e = self.elastic_pars
        
        ess = stress.EpsSigSolver(name = self.name,
                                              symmetry = self.elastic_pars.symmetry,
                                              unitcell = self.cell,
                                              c11=e.c11, c12=e.c12, c13=e.c13, c14=e.c14, c15=e.c15, c16=e.c16,
                                              c22=e.c22, c23=e.c23, c24=e.c24, c25=e.c25, c26=e.c26,
                                              c33=e.c33, c34=e.c34, c35=e.c35, c36=e.c36,
                                              c44=e.c44, c45=e.c45, c46=e.c46,
                                              c55=e.c55, c56=e.c56,
                                              c66=e.c66)
        return ess

    
    def get_ipfkey(self, direction = ovec.Vector3d.zvector()):
        """
        Set `self.ipfkey`, the inverse pole figure colour key of the phase point group.

        Parameters
        ----------
        direction : orix.vector.Vector3d
            Sample direction for the IPF colours. Default z.

        See https://orix.readthedocs.io/en/stable/tutorials/inverse_pole_figures.html
        """
        self.ipfkey = opl.IPFColorKeyTSL(self.orix_phase.point_group, direction = direction)
        
        
        
    def compute_powder_spec(self, wl, min_tth=0, max_tth=25, doplot=False):
        """
        Simulate the X-ray powder pattern I(two-theta) with Dans_Diffraction.

        Parameters
        ----------
        wl : float
            X-ray wavelength (Angstrom).
        min_tth, max_tth : float
            Two-theta range (deg).
        doplot : bool
            Plot the pattern.

        Notes
        -----
        Sets `self.powder_spec` = [tth, intensity], with intensity normalised to 1
        for the strongest peak.
        """
    
        E_kev = X_ray_energy(wl)
        self.str_dans.Scatter.setup_scatter(scattering_type='x-ray', energy_kev=E_kev, min_twotheta=min_tth, max_twotheta=max_tth)
    
        # simulate powder pattern
        tth, ints, _ = self.str_dans.Scatter.powder(units='twotheta')  # tth, Intensity coordinates of powder pattern
        ints = ints/ints.max()  # normalize intensity
        
        self.powder_spec = [tth, ints]
        
        if doplot:
            pl.figure()
            pl.plot(tth, ints,'-')
            pl.xlabel('tth deg')
            pl.ylabel('normalized Intensity')
            pl.title('xray powder spectrum - ' + self.name)
    

    
    def find_strongest_peaks(self, Imin=0.1, Nmax=30, prominence = 0.1, doplot=False):
        """
        Find the strongest peaks in the simulated powder pattern.

        Runs scipy.signal.find_peaks on `self.powder_spec` (see
        compute_powder_spec) and keeps peaks sorted by decreasing intensity.

        Parameters
        ----------
        Imin : float
            Minimum normalised intensity of a peak.
        Nmax : int
            Maximum number of peaks kept.
        prominence : float
            Minimum peak prominence.
        doplot : bool
            Plot the pattern with the selected peaks.

        Notes
        -----
        Sets `self.strong_peaks` = [tth_list, intensity_list].
        """
        
        if not hasattr(self, 'powder_spec'):
            raise AttributeError('No powder spectrum. Run compute_powder_spec first')
        tth, I = self.powder_spec[0], self.powder_spec[1]
        
        pksindx, pksI = scipy.signal.find_peaks(I, height=Imin, prominence=prominence)
        pks = tth[pksindx].tolist()
        pksI = list(pksI.values())[0].tolist()  # pksI returned in a dict. convert it to an array
    
        # sort peaks by intensity
        pks_sorted = [l1 for (l2, l1) in sorted(zip(pksI,pks), key=lambda x: x[0], reverse=True)]
        pksI_sorted = [l2 for (l2, l1) in sorted(zip(pksI,pks), key=lambda x: x[0], reverse=True)]
    
        # take only the most intense peaks
        if len(pks_sorted) > Nmax:
            pks_sorted = pks_sorted[:Nmax]
            pksI_sorted = pksI_sorted[:Nmax]
    
        self.strong_peaks = [pks_sorted, pksI_sorted]
        
        if doplot:
            pl.figure()
            pl.plot(tth, I,'-')
            pl.vlines(x=pks_sorted, ymin=0, ymax=1, colors='red', lw=.5)
            pl.xlabel('tth deg')
            pl.ylabel('normalized Intensity')
            pl.title('strongest diffraction peaks - ' + self.name)
           
        
        
    # RING TABLE
    ##############

    def compute_rings(self, dsmax, dsmin=0., wl=None):
        """
        Table of the diffraction rings of the phase, up to d* = dsmax.

        One row per distinct d-spacing, from the reflection list and the structure
        factors of Dans_Diffraction (no simulated profile). Space-group absences
        have |F|^2 = 0 and are left out. Sets `self.rings`, a dict of arrays:

        - ds, d : d* (1/Angstrom) and d (Angstrom)
        - mult : number of hkl on the ring (h and -h counted)
        - F2 : |F|^2 of one reflection (mean over the ring)
        - I : expected ring intensity mult x |F|^2, normalised to 1 for the strongest ring.
          Lorentz-corrected 3DXRD intensities (utils.lorentz_intensity) scale with it
          (no powder 1/Q^2 factor, no polarisation).
        - hkl : one label per family of equivalent reflections on the ring, e.g. '1 0 1'
          or '3 3 3; 5 1 1' (accidental overlap)
        - rank : rank by decreasing I (0 = strongest)
        - active : bool, ring used in the phase masks (see select_rings). All True.

        Parameters
        ----------
        dsmax : float
            Maximum d* (1/Angstrom).
        dsmin : float
            Minimum d*.
        wl : float, optional
            X-ray wavelength (Angstrom) for the atomic form factors. Default 0.3.
        """
        wl = 0.3 if wl is None else wl
        x = self.str_dans
        x.Scatter.setup_scatter(scattering_type='x-ray', energy_kev=X_ray_energy(wl), output=False)
        hkl = x.Cell.all_hkl(maxq=2 * np.pi * dsmax)
        hkl = hkl[np.abs(hkl).sum(axis=1) > 0].astype(int)
        ds = x.Cell.Qmag(hkl) / (2 * np.pi)
        sel = (ds <= dsmax) & (ds >= dsmin)
        hkl, ds = hkl[sel], ds[sel]
        F2 = x.Scatter.intensity(hkl, 'xray')
        sel = F2 > 1e-6 * F2.max()       # absences
        hkl, ds, F2 = hkl[sel], ds[sel], F2[sel]
        o = np.argsort(ds)
        hkl, ds, F2 = hkl[o], ds[o], F2[o]

        # rings: equal d* (symmetry equivalents and accidental overlaps)
        edges = np.r_[0, np.nonzero(np.diff(ds) > 1e-6 * ds[1:])[0] + 1, len(ds)]
        asu = _ReflectionFamilies(self.symmetry['ops'] if hasattr(self, 'symmetry') else None)
        cols = {k: [] for k in ['ds', 'mult', 'F2', 'I', 'hkl']}
        for a, b in zip(edges[:-1], edges[1:]):
            cols['ds'].append(ds[a:b].mean())
            cols['mult'].append(b - a)
            cols['F2'].append(F2[a:b].mean())
            cols['I'].append(F2[a:b].sum())
            cols['hkl'].append(asu.labels(hkl[a:b]))
        rings = {k: np.array(v) for k, v in cols.items()}
        rings['I'] = rings['I'] / rings['I'].max()
        rings['d'] = 1 / rings['ds']
        rings['rank'] = np.argsort(np.argsort(-rings['I']))
        rings['active'] = np.ones(len(rings['ds']), dtype=bool)
        self.rings = rings
        self.rings_dsmax = dsmax
        return rings


    def select_rings(self, top=None, Imin=None, dsmin=None, dsmax=None, hkl=None, rows=None,
                     active=True, reset=False):
        """
        Set rings active (used in the phase masks) or inactive.

        The criteria given are combined (AND); rings that match get `active`,
        the others keep their state, unless reset=True (all set to `not active`
        first).

        Parameters
        ----------
        top : int, optional
            The `top` strongest rings (by I).
        Imin : float, optional
            Rings with I >= Imin.
        dsmin, dsmax : float, optional
            d* range.
        hkl : list, optional
            Rings holding one of these reflections, e.g. [(1, 0, 1), '2 0 3'].
            Any member of a family can be given.
        rows : list of int, optional
            Row numbers in self.rings (as shown by show_rings).
        active : bool
            State given to the matching rings.
        reset : bool
            Set all rings to `not active` first.
        """
        r = self.rings
        m = np.ones(len(r['ds']), dtype=bool)
        if top is not None:
            m &= r['rank'] < top
        if Imin is not None:
            m &= r['I'] >= Imin
        if dsmin is not None:
            m &= r['ds'] >= dsmin
        if dsmax is not None:
            m &= r['ds'] <= dsmax
        if rows is not None:
            mr = np.zeros_like(m)
            mr[np.asarray(rows, dtype=int)] = True
            m &= mr
        if hkl is not None:
            asu = _ReflectionFamilies(self.symmetry['ops'] if hasattr(self, 'symmetry') else None)
            wanted = set(asu.labels(np.array([_parse_hkl(h) for h in hkl])).split('; '))
            m &= np.array([bool(wanted & set(lab.split('; '))) for lab in r['hkl']])
        if reset:
            r['active'][:] = not active
        r['active'][m] = active
        return np.count_nonzero(r['active'])


    def active_ds(self):
        """d* of the active rings."""
        return self.rings['ds'][self.rings['active']]


    def show_rings(self, n=None, active_only=False, sort='ds', wl=None):
        """
        Print the ring table.

        Parameters
        ----------
        n : int, optional
            Number of rows printed (default all).
        active_only : bool
            Only the active rings.
        sort : {'ds', 'I'}
            Row order: by d* or by decreasing intensity.
        wl : float, optional
            Wavelength (Angstrom): adds a two-theta column.
        """
        r = self.rings
        idx = np.argsort(-r['I']) if sort == 'I' else np.arange(len(r['ds']))
        if active_only:
            idx = idx[r['active'][idx]]
        if n is not None:
            idx = idx[:n]
        head = f"{'row':>4} {'on':>2} {'d*':>8} {'d':>7}" + (f" {'2th':>7}" if wl else '') + \
               f" {'mult':>4} {'I':>7} {'rank':>4}  hkl"
        lines = [f'{self.name}: {np.count_nonzero(r["active"])} of {len(r["ds"])} rings active', head]
        for i in idx:
            tth = f" {np.degrees(2 * np.arcsin(r['ds'][i] * wl / 2)):7.3f}" if wl else ''
            lines.append(f"{i:4d} {'x' if r['active'][i] else '.':>2} {r['ds'][i]:8.5f} {r['d'][i]:7.4f}{tth}"
                         f" {r['mult'][i]:4d} {r['I'][i]:7.4f} {r['rank'][i]:4d}  {r['hkl'][i]}")
        print('\n'.join(lines))


    def rings_to_hdf(self, group):
        """Write the ring table (and dsmax) to an h5py group."""
        for k, v in self.rings.items():
            if k in group:
                del group[k]
            if k == 'hkl':
                group.create_dataset(k, data=np.array(v, dtype=object), dtype=h5string())
            else:
                group.create_dataset(k, data=v)
        group.attrs['dsmax'] = self.rings_dsmax


    def rings_from_hdf(self, group):
        """Read the ring table written by rings_to_hdf."""
        r = {k: group[k][()] for k in group}
        r['hkl'] = np.array([h.decode() if isinstance(h, bytes) else h for h in r['hkl']])
        r['active'] = r['active'].astype(bool)
        self.rings = r
        self.rings_dsmax = float(group.attrs['dsmax'])
        return r


# UTILS
###########################

def load_CS_from_cif(cif_path, name='', pid = -1):
    """
    Create a CS from a cif file.

    Parameters
    ----------
    cif_path : str
        Path to the cif file.
    name : str
        Phase name. If empty, the name in the cif file is used.
    pid : int
        Phase id, unique to the phase (used as phase label in pixelmap and in
        ImageD11 columnfiles).

    Returns
    -------
    CS
    """
    cs = CS(name, pid, cif_path)
    
    if name == '':
        cs.name = cs.str_dans.name
        try:
            cs.name[0]
        except:
            print('no phase name found in cif file. Please enter a name for the structure')
    return cs



def cif_to_str(file_path):
    """Return the content of a cif file as a string, or None if the file is not found."""
    try:
        with open(file_path, 'r') as file:
            cif_str = file.read()
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        return None
    return cif_str



def str_to_cif(file_content, output_file_path):
    """Write a cif string to `output_file_path`."""
    try:
        with open(output_file_path, 'w') as output_file:
            output_file.write(file_content)
        print(f"File '{output_file_path}' created successfully.")
    except Exception as e:
        print(f"Error: {e}")
    

    
def cif_to_list(file_path):
    """Return the lines of a cif file as a list of strings."""
    file_text_list = []
    try:
        with open(file_path, 'r') as file:
            for line in file:
                file_text_list.append(line.strip())
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
    return file_text_list




def list_to_cif(file_text_list, output_file_path):
    """Write a list of strings (lines of a cif file) to `output_file_path`."""
    try:
        with open(output_file_path, 'w') as output_file:
            for line in file_text_list:
                output_file.write(line + '\n')
        print(f"File '{output_file_path}' created successfully.")
    except Exception as e:
        print(f"Error: {e}")


def X_ray_energy(wl):
    """Return the X-ray energy (keV) for wavelength `wl` (Angstrom)."""
    E_kev = 6.62607015e-34*2.99792e8/(wl*1e-10) / 1.60218e-19 / 1e3
    return E_kev


# SYMMETRY CHECKS
###########################

def _parse_hkl(h):
    """(h, k, l) from a tuple or a string such as '1 0 -1'."""
    if isinstance(h, str):
        h = h.replace(',', ' ').split()
    return [int(v) for v in h]


def h5string():
    """h5py variable-length string dtype."""
    import h5py
    return h5py.string_dtype()


class _ReflectionFamilies:
    """Labels of families of equivalent reflections (point group of the operators + Friedel)."""
    def __init__(self, ops=None):
        rots = [np.array(gemmi.Op(o).rot) // gemmi.Op.DEN for o in ops] if ops else [np.eye(3, dtype=int)]
        rots = {tuple(r.ravel()) for r in rots} | {tuple((-r).ravel()) for r in rots}   # Friedel
        self.rots = np.array([np.array(r).reshape(3, 3) for r in rots])

    def label(self, h):
        """Representative of the family of h: the largest equivalent (h, k, l) in lexical order."""
        eq = np.einsum('i,nij->nj', np.asarray(h, dtype=int), self.rots)   # h' = h R
        return tuple(int(v) for v in max(map(tuple, eq)))

    def labels(self, hkl):
        """'h k l' of each distinct family in the array hkl, joined by '; '."""
        fams = {self.label(h) for h in np.atleast_2d(hkl)}
        return '; '.join(' '.join(str(v) for v in f) for f in sorted(fams, reverse=True))


def check_cif_symmetry(cif_path, warn=True, symprec=1e-3):
    """
    Compare the space group written in a cif file with that of its symmetry operators.

    Parameters
    ----------
    cif_path : str
    warn : bool
        Warn when the number is missing or does not match the operators, or when
        the setting is not standard.
    symprec : float
        spglib tolerance.

    Returns
    -------
    dict
        ops (list of 'x,y,z' strings), number and symbol (from the operators, spglib),
        cif_number, cif_hm (from the cif header), consistent (bool),
        standard_setting (operators give the absences of the standard setting of that
        number, which ImageD11 / xfab assume), centring (lattice letter of the operators).
    """
    b = gemmi.cif.read(cif_path).sole_block()
    ops = (b.find_values('_space_group_symop_operation_xyz')
           or b.find_values('_symmetry_equiv_pos_as_xyz'))
    ops = [gemmi.cif.as_string(o) for o in ops]
    hm = b.find_value('_space_group_name_H-M_alt') or b.find_value('_symmetry_space_group_name_H-M')
    hm = gemmi.cif.as_string(hm) if hm else None
    num = b.find_value('_space_group_IT_number') or b.find_value('_symmetry_Int_Tables_number')
    num = int(gemmi.cif.as_number(num)) if num and not gemmi.cif.is_null(num) else None
    name = os.path.basename(cif_path)
    if not ops:
        if warn:
            warnings.warn(f'{name}: no symmetry operators; space group from the header only ({hm}, {num})')
        return dict(ops=[], number=num, symbol=hm, cif_number=num, cif_hm=hm, consistent=True,
                    standard_setting=True, centring=(hm or 'P').strip()[0])

    keys = ['_cell_length_a', '_cell_length_b', '_cell_length_c',
            '_cell_angle_alpha', '_cell_angle_beta', '_cell_angle_gamma']
    cell = [gemmi.cif.as_number(b.find_value(k)) for k in keys]
    gops = [gemmi.Op(o) for o in ops]
    rot = np.array([np.array(o.rot) // gemmi.Op.DEN for o in gops], dtype='intc')
    tr = np.array([np.array(o.tran) / gemmi.Op.DEN for o in gops])
    lattice = np.array(gemmi.UnitCell(*cell).orth.mat).T
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Set OLD_ERROR_HANDLING')
        t = spglib.get_spacegroup_type_from_symmetry(rot, tr, lattice, symprec=symprec)
    if t is None:
        raise ValueError(f'{name}: the symmetry operators do not form a space group')

    given = gemmi.GroupOps(gops)
    std = gemmi.find_spacegroup_by_number(t.number).operations()
    r = range(-6, 7)
    same_absences = all(given.is_systematically_absent([h, k, l]) == std.is_systematically_absent([h, k, l])
                        for h in r for k in r for l in r)
    res = dict(ops=ops, number=t.number, symbol=t.international, cif_number=num, cif_hm=hm,
               consistent=(num == t.number), standard_setting=same_absences, centring=_centring(gops))
    if warn:
        if num is None:
            warnings.warn(f'{name}: no space group number in the cif; {t.number} ({t.international}) '
                          f'from its {len(ops)} symmetry operators.')
        elif num != t.number:
            warnings.warn(f'{name}: the cif says {hm!r} / {num}, but its {len(ops)} symmetry operators give '
                          f'{t.number} ({t.international}). Check the cif (header or operators), or use '
                          f'another cif. pf3dxrd uses the operators.')
        if not same_absences:
            warnings.warn(f'{name}: non-standard setting ({res["centring"]}-centred cell of {t.international}).')
    return res


def _centring(gops):
    """Lattice letter from the pure translations among the operators."""
    ident = gemmi.Op('x,y,z').rot
    t = {tuple(np.array(o.tran) / gemmi.Op.DEN % 1) for o in gops if o.rot == ident}
    t.discard((0.0, 0.0, 0.0))
    letters = {(0.5, 0.5, 0.0): 'C', (0.0, 0.5, 0.5): 'A', (0.5, 0.0, 0.5): 'B', (0.5, 0.5, 0.5): 'I'}
    if not t:
        return 'P'
    if len(t) == 1:
        return letters.get(t.pop(), '?')
    if len(t) == 3 and t <= set(letters) - {(0.5, 0.5, 0.5)}:
        return 'F'
    if len(t) == 2:
        return 'R'
    return '?'
