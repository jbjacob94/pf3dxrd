"""
Strain and stress from UBI matrices, for pixels or grains of a pixelmap.

Uses ImageD11.stress.EpsSigSolver with the elastic constants stored in the
phase CS (see crystal_structure.CS.add_elastic_constants).
"""

import numpy as np
from tqdm import tqdm




# Bulk grain strain/stress (directly computed from a set of ubis)
###############################################################
def solve_strain_stress(EpsSigSolver, ubis, pname, **kwargs):
    """
    Compute strain and stress for a list of UBIs with an EpsSigSolver.

    Results are not returned: they are stored as attributes of `EpsSigSolver`
    (eps_*, sigma_*, ...).

    Parameters
    ----------
    EpsSigSolver : ImageD11.stress.EpsSigSolver
        Solver holding the elastic constants and the reference unit cell.
    ubis : list of (3, 3) arrays
        UBI matrices.
    pname : str
        Phase name (not used).
    **kwargs
        m_exponent : float
            Exponent m of the Seth-Hill finite strain E = 1/2m (U^2m - I). Default 1.
        reference_frame : {'Lab', 'Grain'}
            Frame in which strain and stress are computed. Default 'Lab'.
        output_format : {'tensor', 'voigt', 'mandel', 'xfab', 'default'}
            Format of strain and stress. Default 'default'.
        deviatoric : bool
            Compute deviatoric tensors. Default False.
        invariants : bool
            Compute invariants. Default False.
        principal_components : bool
            Compute principal components. Default False.
        deviatoric_pc : bool
            Principal components of the deviatoric tensors instead (needs
            deviatoric=True). Default False.
    """
    # extract keyword arguments
    m_exponent = kwargs.get('m_exponent', 1)
    reference_frame = kwargs.get('reference_frame', 'Lab')
    output_format = kwargs.get('output_format', 'default')
    deviatoric = kwargs.get('deviatoric', False)
    invariants = kwargs.get('invariants', False)
    principal_components = kwargs.get('principal_components', False)
    deviatoric_pc = kwargs.get('deviatoric_pc', False)
    
    assert reference_frame in ['Lab','Grain'], 'reference_frame must be either "Lab" or "Grain" '
    assert output_format in ['tensor','default','voigt','mandel','xfab'], 'unrecognized output format'
    
    # initialize strain stress solver
    ess = EpsSigSolver
    ess.UBIs = ubis
    
    # compute strain & stress
    print('computing deformation gradient tensor...')
    ess.compute_Deformation_Gradient_Tensors()
    
    print('computing strain and stress...')
    if reference_frame == 'Lab':
        ess.strain2stress_Lab(m = m_exponent)
    else:
        reference_frame = 'Ref'
        ess.strain2stress_Ref(m = m_exponent)
        
    # compute additional properties : deviatoric tensor, eigen decomposition etc.
    if any([deviatoric, invariants, principal_components]):
        print('computing additional properties')
    
    if deviatoric:
        ess.deviatoric_tensors()
        
    if invariants:
        ess.invariant_props(f'eps_{reference_frame}')
        ess.invariant_props(f'sigma_{reference_frame}')
        
    if principal_components:
        if deviatoric_pc and deviatoric:
            ess.compute_principal_components(f'eps_{reference_frame}_d')
            ess.compute_principal_components(f'sigma_{reference_frame}_d')
        else:
            ess.compute_principal_components(f'eps_{reference_frame}')
            ess.compute_principal_components(f'sigma_{reference_frame}')        
        
    # convert tensors to 6-component vecs
    if output_format != 'tensor':
        print('converting tensors to vecs...')
        ess.convert_tensors_to_vecs(output_format)
    
    

    
def xmap_strain_stress_px(xmap, pname, stress_unit='MPa', B0 = None, overwrite_xmap=False, verbose=False, **kwargs):
    """
    Compute strain and stress for the pixel UBIs of one phase and add them to xmap.

    Each strain / stress property of the solver is added as a data column of
    xmap ('eps' renamed 'strain', 'sigma' renamed 'stress'), with inf for pixels
    outside the phase.

    Parameters
    ----------
    xmap : pixelmap.Pixelmap
        Pixel map with a UBI column (indexing done).
    pname : str
        Phase name, must be in xmap.phases.
    stress_unit : str
        Unit of the elastic constants.
    B0 : array, shape (6,), optional
        Reference cell [a, b, c, alpha, beta, gamma]. Default: cell of the phase
        in xmap.phases.
    overwrite_xmap : bool
        Overwrite existing strain / stress columns.
    verbose : bool
        Print the columns added.
    **kwargs
        Passed to solve_strain_stress.
    """
    # initialize strain stress solver
    cs = xmap.phases.get(pname).copy()
    pxsel = xmap.get_phase_mask(pname) & np.isfinite(xmap.UBI).all(axis=(1, 2))  # skip non-indexed pixels (NaN UBI)
    ubis = xmap.UBI[pxsel]
    
    if B0 is not None:
        assert B0.shape == (6,), 'wrong shape for B0. Must be an 6-component 1D array [a,b,c,alpha,beta,gamma]'
        cs.cell = B0
    
    ess = cs.to_EpsSigSolver()  
    ess.stress_unit=stress_unit
    print(f'computing strain with d_zero unitcell: {ess.unitcell}')

    # compute strain and stress for pixels 
    solve_strain_stress(ess, ubis, pname, **kwargs)
    
    # select data columns to add to xmap
    alldata = [d for d in dir(ess) if any(['eps' in d, 'sigma' in d])]  # all strain / stress related columns
    
    output_format =  kwargs.get('output_format', 'default')
    if not output_format or output_format=='tensor':
        to_keep  = alldata
    else:
        to_keep = [d for d in alldata if ess.__getattribute__(d)[0].shape != (3,3) or d.endswith('eigvecs') ]
    
    for dname in to_keep:
        data = np.array(ess.__getattribute__(dname), copy=True)
        dname = dname.replace('eps','strain').replace('sigma','stress')
        
        if isinstance(data[0], (float, int)):
            init_array = np.full(xmap.xyi.shape, np.inf)
        else:
            init_array = np.full(xmap.xyi.shape + data[0].shape, np.inf)
        
        if verbose:
            print(f'addding {dname} {init_array.shape} to xmap')
                
        if overwrite_xmap or dname not in xmap.titles():
            xmap.add_data(init_array, dname)

        xmap.update_pixels(dname, data, selection_mask=pxsel)

        # sanity check: make sure data written in xmap is the same as in EpsSigsolver
        if not np.allclose(xmap.get(dname)[pxsel], data):
            raise ValueError(f'{dname}: data in pixelmap dont match with EpsSigSolver')
        

def xmap_strain_stress_grains(xmap, pname, stress_unit='MPa', B0 = None, overwrite_xmap=False, **kwargs):
    """
    Compute strain and stress for the grain UBIs of one phase and map them on xmap.

    Each property is set as a grain attribute and mapped on the grid with
    xmap.map_grain_prop ('eps' renamed 'strain', 'sigma' renamed 'stress').

    Parameters
    ----------
    xmap : pixelmap.Pixelmap
        Pixel map with grains.
    pname : str
        Phase name, must be in xmap.phases.
    stress_unit : str
        Unit of the elastic constants.
    B0 : array, shape (6,), optional
        Reference cell [a, b, c, alpha, beta, gamma]. Default: cell of the phase
        in xmap.phases.
    overwrite_xmap : bool
        Not used.
    **kwargs
        Passed to solve_strain_stress.
    """
    # initialize strain stress solver
    cs = xmap.phases.get(pname).copy()
    glist = xmap.grains.select_by_phase(pname)
    ubis = xmap.grains.get_all('ubi', pname)
    
    if B0 is not None:
        assert B0.shape == (6,), 'wrong shape for B0. Must be an 6-component 1D array [a,b,c,alpha,beta,gamma]'
        cs.cell = B0
    
    ess = cs.to_EpsSigSolver()  
    ess.stress_unit=stress_unit
    print(f'computing strain with d_zero unitcell: {ess.unitcell}')
    
    # compute strain and stress for selected grains
    solve_strain_stress(ess, ubis, pname, **kwargs)
    
    # select data columns to add to xmap
    alldata = [d for d in dir(ess) if any(['eps' in d, 'sigma' in d])]  # all strain / stress related columns
    
    output_format =  kwargs.get('output_format', 'default')
    if not output_format or output_format=='tensor':
        to_keep  = alldata
    else:
        to_keep = [d for d in alldata if ess.__getattribute__(d)[0].shape != (3,3) or d.endswith('eigvecs') ]
    
    for dname in to_keep:
        data = np.array(ess.__getattribute__(dname))
        dname = dname.replace('eps','strain').replace('sigma','stress')
        # add data as new grain attribute
        for g,val in tqdm( zip(glist,data) ):
            setattr(g, dname, val)
        
        # map grain prop to xmap
        xmap.map_grain_prop(dname, pname)


        
