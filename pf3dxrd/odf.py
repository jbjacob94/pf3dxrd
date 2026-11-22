"""
Orientation / pole-figure density plotting for a list of orientations without polar artifacts.

Core idea
---------
Any density estimate done on a regular (theta, phi) grid blows up near the
poles because grid-cell *area* shrinks to zero there. This script instead:

  1. Estimates the density with a von Mises-Fisher (spherical Gaussian)
     kernel, summed over the input unit vectors -- scipy.stats.vonmises_fisher.
  2. Evaluates that density on a HEALPix grid (healpy), which is equal-area
     by construction -> no pole singularity, ever.
  3. For crystallography-style circular pole figures, resamples the HEALPix
     map onto a Lambert equal-area (Schmidt) projection for plotting, using
     bilinear interpolation (healpy.get_interp_val) so the render stays
     smooth all the way to the pole at the center of the plot.

Works for:
  - generic 3D orientation data (any Nx3 array of vectors, need not be
    crystallographic) via `vmf_kde_healpix` + `plot_mollweide`
  - crystallographic poles (antipodal, i.e. v ~ -v) via `antipodal=True`
    and `plot_pole_figure`
"""

import numpy as np
import healpy as hp
from scipy.stats import vonmises_fisher
import matplotlib.pyplot as plt

import ImageD11.unitcell
import orix.vector as ovec
from pf3dxrd.pf3dxrd import crystal_structure



# --------------------------------------------------------------------------
# 1. pole direction extraction 
# --------------------------------------------------------------------------
def get_poles(cs, orient_mats, miller, symmetrise=False):
    """
    Extract pole directions for a set of grain orientations.

    Parameters
    ----------
    cs : crystal structure object
    orient_mats : (N,3,3) array of orientation matrices
    miller : array-like, shape (M, 3) or (M, 4)
        Direction indices. 3 columns -> standard Miller [uvw]; 4 columns ->
        Miller-Bravais [uvtw] (hexagonal/trigonal 4-index notation, with the
        redundant index t = -(u+v)). Auto-detected from the trailing
        dimension of `miller` -- no need to pass the convention explicitly.
    symmetrise : bool
        Expand each direction to its full point-group-equivalent family
        before computing poles (see note below on when this makes sense).
    """
    uc = ImageD11.unitcell.unitcell(cs.cell, symmetry=cs.spg_no)
    sym = cs.orix_phase.point_group

    o = uc.get_orix_orien_fast(orient_mats)

    miller = np.asarray(miller)
    n_idx = miller.shape[-1]
    if n_idx == 4:
        m = ovec.Miller(UVTW=miller, phase=cs.orix_phase)
    elif n_idx == 3:
        m = ovec.Miller(uvw=miller, phase=cs.orix_phase)
    else:
        raise ValueError(
            f"miller must have 3 (uvw) or 4 (UVTW) indices per row, "
            f"got shape {miller.shape}"
        )

    if symmetrise:
        m = m.symmetrise(unique=False)

    poles = o.inv().outer(m)
    return poles


def estimate_pole_densities(cs, orient_mats, miller_list, symmetrise=True, kappa=50, nside=32, downsampling_fact=None, cutoff_sigma=6.):
    """
    Estimate pole densities for a list of crystallographic orientations.
    
    See odf.vmf_kde for details
    """

    densities = []
    nsides = []

    for miller in miller_list:
        # Get poles as vectors
        poles = get_poles(cs, orient_mats, miller, symmetrise)
        vecs = ovec.Vector3d(poles.flatten()).data
        # sub-sampling using random selection mask
        if downsampling_fact is not None:
            sel = np.random.choice([True,False], len(vecs), p=(downsampling_fact, 1-downsampling_fact))
            vecs = vecs[sel]
            
        # KDE
        density, nside_out = vmf_kde(vecs,
                                     kappa=kappa,
                                     nside=nside,
                                     local_disc=True,
                                     cutoff_sigma=cutoff_sigma,
                                     antipodal=True)

        densities.append(density)
        nsides.append(nside_out)

    return densities, nsides


# --------------------------------------------------------------------------
# 2. KDE on the sphere (equal-area grid, no pole singularity)
# --------------------------------------------------------------------------
def _vmf_log_const(kappa):
    """Numerically stable log of the S^2 VMF normalizing constant.

    Exact: C(kappa) = kappa / (4*pi*sinh(kappa)). sinh(kappa) overflows in
    float64 for kappa gtr-approx 700, so for large kappa we use the
    asymptotic sinh(kappa) ~ exp(kappa)/2 and fold the exp(-kappa) into the
    per-pixel exponent instead (see local_disc_kde), returning here only the
    kappa-dependent prefactor log(kappa) - log(4*pi) [- kappa, added by caller].
    """
    return np.log(kappa) - np.log(4 * np.pi)


def vmf_kde(vectors, kappa=50.0, nside=64, antipodal=True,
                     local_disc=True, cutoff_sigma=6.0):
    """
    Von Mises-Fisher KDE of unit vectors, evaluated on a HEALPix grid.

    Parameters
    ----------
    vectors : (N, 3) array
        Orientation vectors (need not be normalized).
    kappa : float
        VMF concentration parameter. Larger = tighter kernel.
        Rule of thumb: kappa ~ (180/halfwidth_deg)**2 * ~1.6 for a rough match
        to a Gaussian half-width in degrees; just tune by eye.
    nside : int
        HEALPix resolution (must be a power of 2). npix = 12 * nside**2.
        nside=64 -> ~49k pixels, ~0.9 deg resolution: fine for figures.
    antipodal : bool
        If True, treat v and -v as equivalent (standard for crystallographic
        poles / axes, which have no intrinsic direction).
    local_disc : bool
        If True (recommended, and the default), only evaluate each vector's
        kernel within a disc of angular radius `cutoff_sigma / sqrt(kappa)`
        around it (healpy.query_disc), instead of over the full sphere.
    cutoff_sigma : float
        Number of "kernel widths" (1/sqrt(kappa), radians) to keep when
        local_disc=True. Larger = more accurate but slower; 5-6 is a safe
        default (residual mass outside the disc is < 1e-5 of the kernel).

    Returns
    -------
    density : (npix,) array, normalized to sum to 1
    nside : int
    """
    vectors = np.asarray(vectors, dtype=float)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    npix = hp.nside2npix(nside)
    density = np.zeros(npix)
    mus = np.vstack([vectors, -vectors]) if antipodal else vectors

    if local_disc:
        log_pref = _vmf_log_const(kappa)  # = log(kappa) - log(4pi)
        radius = min(np.pi, cutoff_sigma / np.sqrt(kappa))
        for mu in mus:
            pix_idx = hp.query_disc(nside, mu, radius)
            pix_xyz = np.array(hp.pix2vec(nside, pix_idx)).T  # (m, 3)
            dots = pix_xyz @ mu
            # exp(log_pref + kappa*(dot-1)) avoids overflow for large kappa
            density[pix_idx] += np.exp(log_pref + kappa * (dots - 1.0))
    else:
        pix_theta, pix_phi = hp.pix2ang(nside, np.arange(npix))
        pix_xyz = hp.ang2vec(pix_theta, pix_phi)
        for mu in mus:
            rv = vonmises_fisher(mu=mu, kappa=kappa)
            density += rv.pdf(pix_xyz)

    pixel_area = hp.nside2pixarea(nside)
    density *= pixel_area
    density /= density.sum()
    return density, nside


# --------------------------------------------------------------------------
# 3a. Generic full-sphere view (any 3D orientation data)
# --------------------------------------------------------------------------
def plot_mollweide(density, nside, title="Orientation density", cmap="viridis"):
    """Quick full-sphere view using healpy's Mollweide projection."""
    # nside is inferred from len(density); kept as an argument for API symmetry
    # with plot_pole_figure and for clarity at the call site.
    hp.mollview(density, title=title, cmap=cmap, unit="density")
    hp.graticule()


# --------------------------------------------------------------------------
# 3b. Crystallography-style pole figure (upper-hemisphere, equal-area)
# --------------------------------------------------------------------------
def _resample_to_equal_area_grid(density, nside, grid_n=250):
    """Resample a HEALPix map onto a square grid in equal-area disc coords.
    Returns X, Y, Z (Z is NaN outside the unit disc) -- shared by
    plot_pole_figure and plot_pole_figures_grid so both stay in sync.
    """
    x = np.linspace(-1, 1, grid_n)
    y = np.linspace(-1, 1, grid_n)
    X, Y = np.meshgrid(x, y)
    R = np.sqrt(X**2 + Y**2)
    inside = R <= 1.0
 
    r_norm = np.clip(R, 0, 1)
    theta = 2 * np.arcsin(r_norm * np.sin(np.pi / 4))
    phi = np.arctan2(Y, X)
 
    theta_flat = theta[inside]
    phi_flat = np.where(phi[inside] < 0, phi[inside] + 2 * np.pi, phi[inside])
 
    values = hp.get_interp_val(density, theta_flat, phi_flat)
 
    Z = np.full(X.shape, np.nan)
    Z[inside] = values
    return X, Y, Z
 


def plot_pole_figure(density, nside, ax=None, grid_n=250, levels=12,
                    scale='density', title=None, add_colorbar=True, **kwargs):
    """
    Resample a HEALPix density map onto a Lambert equal-area (Schmidt) net
    and render it as a standard circular pole figure. Bilinear interpolation
    (hp.get_interp_val) keeps the center (the pole) smooth -- no artifacts.

    Parameters
    ----------
    density, nside : outputs of vmf_kde_healpix
    ax : matplotlib axes, optional (created if None)
    grid_n : resolution of the square sampling grid before masking to a disc
    levels : int or array-like, passed to contourf
    scale (str): "density" (default) or "mrd"
                 "density" plots `density` as-is (sums to 1 over the sphere)
                 "mrd" rescales to multiples-of-random-distribution (uniform = 1)
    """
    
    if scale not in ("density", "mrd"):
        raise ValueError(f"scale must be 'density' or 'mrd', got {scale!r}")
    if scale == "mrd":
        density = density * hp.nside2npix(nside)
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    X, Y, Z = _resample_to_equal_area_grid(density, nside, grid_n=grid_n)

    cf = ax.contourf(X, Y, Z, levels=levels, **kwargs)
    ax.set_aspect("equal")
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, color="k", linewidth=1))
    ax.axis("off")
    if title:
        ax.set_title(title)
    if add_colorbar:
        cbar_label = "density" if scale == "density" else "pole density (m.r.d.)"
        cbar = plt.colorbar(cf, ax=ax, fraction=0.046, pad=0.04, label=cbar_label)
        cbar.formatter.set_powerlimits((-1, 1)) 
    return ax


# --------------------------------------------------------------------------
# 3c. Multi-panel grid, one pole figure per Miller index, shared colorbar
# --------------------------------------------------------------------------
def plot_pole_figures_grid(densities, nsides, miller_list, ncols=None,
                           panel_size=3.0, grid_n=250, levels=12,
                           suptitle=None, scale="density", **kwargs):
    """
    Plot a list of pole-figure densities (e.g. one per {hkl}) on a shared
    multi-panel figure with one global colorbar.

    Parameters
    ----------
    densities : list of (npix,) arrays -- outputs of vmf_kde_healpix, one
        per Miller index (must be normalized the same way, i.e. all from
        vmf_kde_healpix so they're comparable on one color scale).
    nsides : list of int, same length as densities (nside used for each).
    miller_list : list of (h, k, l) tuples / arrays, same length as
        densities -- used as each panel's title.
    ncols : number of columns; default is ceil(sqrt(n_panels)).
    panel_size : size in inches of each square panel.
    suptitle : optional overall figure title.

    See plot_pole_figure for other input parameters

    Returns
    -------
    fig, axes : the created figure and its axes array (flattened)
    """
    n = len(densities)
    assert len(nsides) == n == len(miller_list), \
        "densities, nsides and miller_list must be the same length"
    if scale not in ("density", "mrd"):
        raise ValueError(f"scale must be 'density' or 'mrd', got {scale!r}")

    if scale == "mrd":
        densities = [d * hp.nside2npix(ns) for d, ns in zip(densities, nsides)]

    if ncols is None:
        ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))

    # Global color scale: resample every panel first so levels/vmin/vmax
    # are consistent, then plot. Cheap relative to the KDE step itself.
    grids = [_resample_to_equal_area_grid(d, ns, grid_n=grid_n)
             for d, ns in zip(densities, nsides)]

    # Update vmin/vmax in kwargs only if not provided
    vmin = min(np.nanmin(Z) for _, _, Z in grids)
    vmax = max(np.nanmax(Z) for _, _, Z in grids)
    if 'vmin' not in kwargs:
        kwargs['vmin'] = vmin
    if 'vmax' not in kwargs:
        kwargs['vmax'] = vmax
    level_bounds = np.linspace(vmin, vmax, levels + 1)

    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(panel_size * ncols, panel_size * nrows))
    axes = np.atleast_1d(axes).ravel()
    
    last_cf = None
    for ax, (X, Y, Z), hkl in zip(axes, grids, miller_list):
        last_cf = ax.contourf(X, Y, Z, levels=level_bounds, extend="both", **kwargs)
        ax.set_aspect("equal")
        ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, color="k", linewidth=1))
        ax.axis("off")
        ax.set_title("{" + " ".join(str(int(m)) for m in hkl) + "}")

    for ax in axes[n:]:
        ax.axis("off")

    if suptitle:
        fig.suptitle(suptitle)

    colorbar_label = "density" if scale == "density" else "pole density (m.r.d.)"

    fig.colorbar(last_cf, ax=axes[:n].tolist(), fraction=0.025, pad=0.02,
                 label=colorbar_label)

    return fig, axes

def miller_to_str(miller_tuple):
    return "{" + " ".join(str(int(m)) for m in miller_tuple) + "}"


# --------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)

    def sample_vmf(mu, kappa, n, rng):
        return vonmises_fisher(mu=mu / np.linalg.norm(mu), kappa=kappa).rvs(n, random_state=rng)

    # Two texture components + a weak background, deliberately including one
    # cluster centered very close to the pole (0,0,1) to stress-test it.
    v1 = sample_vmf(np.array([0.0, 0.0, 1.0]), kappa=80, n=600, rng=rng)   # at the pole
    v2 = sample_vmf(np.array([1.0, 1.0, 0.5]), kappa=40, n=800, rng=rng)  # off-pole
    v3 = rng.normal(size=(150, 3))
    v3 /= np.linalg.norm(v3, axis=1, keepdims=True)                       # near-uniform bg

    data = np.vstack([v1, v2, v3])

    density, nside = vmf_kde_healpix(data, kappa=60, nside=64, antipodal=True)

    fig, ax = plt.subplots(figsize=(6, 6))
    plot_pole_figure(density, nside, ax=ax,
                      title="Equal-area pole figure (pole at center, no artifact)")
    fig.savefig("/home/claude/pole_figure_demo.png", dpi=150, bbox_inches="tight")

    plot_mollweide(density, nside, title="Full-sphere density (Mollweide)")
    plt.savefig("/home/claude/mollweide_demo.png", dpi=150, bbox_inches="tight")

    print("Saved pole_figure_demo.png and mollweide_demo.png")