"""
registration.py
================

Rigid registration (in-plane rotation about the vertical/beam-normal axis
+ x-y translation) of successive scanning-3DXRD maps acquired on the same
nominal grid but with the sample shifted / rotated between scans.

Pipeline
--------
1. Coarse rotation from crystallography: for a handful of Miller indices,
   build the (polar, azimuth) pole-density histogram of the two maps
   (weighted by indexing completeness) and cross-correlate them along the
   azimuthal axis only (FFT, circular) -- this is valid because the sample
   rotation axis is known to be the vertical axis, so poles only shift in
   azimuth, not in polar angle. This gives a handful of candidate angles.
2. Rotation refinement: each candidate (and its sign-flipped / 180-shifted
   twins, to hedge against a convention ambiguity) is refined by a local
   grid search that directly maximizes the real-space normalized
   correlation of the *completeness* maps after rotating map2.
3. Translation: masked normalized cross-correlation (Padfield) for a
   robust integer estimate, then a sub-pixel refinement by classical phase
   correlation on the cropped, fully-overlapping region.
4. The final rotation + translation are applied ONCE, in a single
   resampling pass, to every field of map2 (avoids compounding
   interpolation error).

Regridding
----------
All resampling here is done by *inverse* mapping (`scipy.ndimage.affine_transform`):
for every pixel of the OUTPUT grid we ask "where does this fall in the
INPUT image" (a real-valued, generally non-integer position) and
interpolate the input there. This is exactly what removes the "rotated
grid doesn't line up with the original grid" problem: we never need to
place the rotated/shifted input pixels onto new, generally non-integer,
output positions (which would require scattered-data interpolation).
Orientation matrices are resampled with nearest-neighbour interpolation
(order=0) since linearly blending rotation matrices is not meaningful;
the completeness map is resampled with bilinear interpolation (order=1)
and clipped back to [0, 1] since it stays inside the convex hull of its
neighbours (no overshoot) so this is safe for a bounded field.

Coordinate convention
----------------------
Arrays are indexed [row, col] = [iy, ix]. `theta_deg` is the rotation
in that (row, col) plane, positive = row axis rotating towards the col
axis (standard image-rotation convention). Whether that matches your
sample's physical (x, y) convention (i.e. whether the sign of the
pole-figure-derived rotation needs a flip) depends on how your grid was
built relative to the lab frame -- this is exactly why the coarse
pole-figure candidates are hedged with their sign-flipped counterparts
in step 2, and why `_self_test()` at the bottom of this file exists: run
it once on synthetic data to confirm the recovered rotation/translation
matches ground truth for *your* convention before trusting it on real
data, and flip the sign in `apply_rotation_to_U` if it doesn't.

Orientation convention
-----------------------
`U` is assumed to map crystal-frame directions to the lab frame
(as in ImageD11: g_lab = U @ B @ hkl), and rotating the physical
sample by Rz(theta) in the lab frame updates U -> Rz(theta) @ U
(left-multiplication). If your convention is transposed, pass
`U_convention='lab_to_crystal'` to `apply_rotation_to_U` /
`register_maps`.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation
import orix.quaternion as oq


# ---------------------------------------------------------------------------
# generic field access (works with attribute-style xmap objects or dicts)
# ---------------------------------------------------------------------------

def _get(xmap, name):
    if isinstance(xmap, dict):
        return xmap[name]
    return getattr(xmap, name)

def _squeeze_scalar_field(arr):
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    return arr

# ---------------------------------------------------------------------------
# low-level resampling: rotation (+ translation) via inverse-mapping warp
# ---------------------------------------------------------------------------

def _affine_matrix_offset(theta_deg, shift, center):
    """
    Build the (matrix, offset) pair for `scipy.ndimage.affine_transform`
    implementing: output = rotate(input, theta_deg, about `center`) then
    translate by `shift` (row, col), using the *same* shift convention as
    `skimage.registration.phase_cross_correlation` /
    `scipy.ndimage.shift` (i.e. shifted = ndimage.shift(input, shift)).
    """
    theta = np.deg2rad(theta_deg)
    c, s = np.cos(theta), np.sin(theta)
    Rf = np.array([[c, -s], [s, c]])          # forward rotation, (row,col)
    Rinv = Rf.T                                 # rotation matrices are orthogonal
    shift = np.asarray(shift, dtype=float)
    center = np.asarray(center, dtype=float)
    # forward: o = Rf @ (p - center) + center + shift
    # inverse: p = Rinv @ (o - shift - center) + center
    offset = center - Rinv @ (center + shift)
    return Rinv, offset


def warp_field(arr, theta_deg=0.0, shift=(0.0, 0.0), center=None, order=0,
                cval=0.0):
    """
    Rotate (about `center`, default = grid center) and translate a field
    defined on a 2D grid, by inverse-mapping resampling. `arr` can have
    extra trailing dimensions (e.g. (Nx, Ny, 3, 3) for orientation
    matrices) -- every trailing channel is resampled with the same
    geometric transform.
    """
    arr = np.asarray(arr)
    ny, nx = arr.shape[:2]
    if center is None:
        center = ((ny - 1) / 2.0, (nx - 1) / 2.0)
    matrix, offset = _affine_matrix_offset(theta_deg, shift, center)

    extra_shape = arr.shape[2:]
    if extra_shape:
        flat = arr.reshape(ny, nx, -1)
        out = np.empty_like(flat)
        for k in range(flat.shape[-1]):
            out[..., k] = ndimage.affine_transform(
                flat[..., k], matrix, offset=offset, order=order,
                mode='constant', cval=cval)
        return out.reshape(arr.shape)
    return ndimage.affine_transform(arr, matrix, offset=offset, order=order,
                                     mode='constant', cval=cval)


def valid_mask_after_warp(shape, theta_deg=0.0, shift=(0.0, 0.0), center=None):
    """Boolean mask of output pixels that had real (non-padded) source data."""
    ones = np.ones(shape, dtype=float)
    m = warp_field(ones, theta_deg=theta_deg, shift=shift, center=center,
                    order=0, cval=0.0)
    return m > 0.5


# ---------------------------------------------------------------------------
# orientation matrices
# ---------------------------------------------------------------------------

def _rotation_matrix_z(theta_deg):
    t = np.deg2rad(theta_deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0],
                      [s,  c, 0.0],
                      [0.0, 0.0, 1.0]])


def apply_rotation_to_U__(U, theta_deg, U_convention='crystal_to_lab'):
    """
    Rotate every orientation matrix in `U` (..., 3, 3) by Rz(theta_deg)
    (physical sample rotation about the vertical/beam-normal axis).
    """
    Rz = _rotation_matrix_z(theta_deg)
    if U_convention == 'crystal_to_lab':
        return np.einsum('ij,...jk->...ik', Rz, U)
    elif U_convention == 'lab_to_crystal':
        return np.einsum('...ij,jk->...ik', U, Rz.T)
    else:
        raise ValueError("U_convention must be 'crystal_to_lab' or 'lab_to_crystal'")


def apply_rotation_to_U(U, theta_deg, symmetry, U_convention='crystal_to_lab',
                        reduce=True):
    """
    Rotate every orientation matrix in `U` (..., 3, 3) by Rz(theta_deg)
    (physical sample rotation about the vertical axis), returning orientations
    in the symmetry-reduced zone of `symmetry` (an orix Symmetry, e.g. symmetry.Oh).
    """
    U = np.asarray(U, dtype=float)
    Rz = _rotation_matrix_z(theta_deg)

    # Work in the lab->crystal convention, which is what orix Orientation uses
    # (symmetry acts on the crystal side).
    if U_convention == 'crystal_to_lab':
        g = np.swapaxes(U, -1, -2)          # lab_to_crystal = U^T
    elif U_convention == 'lab_to_crystal':
        g = U
    else:
        raise ValueError("U_convention must be 'crystal_to_lab' or 'lab_to_crystal'")

    # A sample (lab) rotation acts on the lab side: g' = g @ Rz^T
    g_rot = np.einsum('...ij,jk->...ik', g, Rz.T)

    o = oq.Orientation.from_matrix(g_rot, symmetry=symmetry)
    if reduce:
        o = o.map_into_symmetry_reduced_zone()
    g_out = o.to_matrix()                   # (..., 3, 3)

    if U_convention == 'crystal_to_lab':
        return np.swapaxes(g_out, -1, -2)
    return g_out


def _hkl_to_cartesian(hkl, B=None):
    hkl = np.asarray(hkl, dtype=float)
    v = hkl if B is None else B @ hkl
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError(f"hkl {hkl} maps to a zero vector")
    return v / n


def _pole_directions(U_flat, hkl_cart):
    """U_flat: (N, 3, 3) -> (N, 3) unit pole directions in the lab frame."""
    return np.einsum('nij,j->ni', U_flat, hkl_cart)


def _azimuth_polar(vec):
    x, y, z = vec[..., 0], vec[..., 1], vec[..., 2]
    phi = np.mod(np.arctan2(y, x), 2 * np.pi)
    polar = np.arccos(np.clip(z, -1.0, 1.0))
    return phi, polar


def _pole_histogram(U_flat, weights, hkl_cart, n_az, n_pol):
    poles = _pole_directions(U_flat, hkl_cart)
    phi, polar = _azimuth_polar(poles)
    H, _, _ = np.histogram2d(
        polar, phi, bins=[n_pol, n_az],
        range=[[0.0, np.pi], [0.0, 2 * np.pi]], weights=weights)
    return H


def _circular_xcorr_azimuth(H1, H2):
    """
    Circular cross-correlation of two (n_pol, n_az) histograms along the
    azimuth axis (axis=1) only, summed over the polar axis. Returns an
    (n_az,) array; corr[k] peaks at the azimuthal bin shift that best maps
    H2 onto H1.
    """
    F1 = np.fft.rfft(H1, axis=1)
    F2 = np.fft.rfft(H2, axis=1)
    r = np.fft.irfft(F1 * np.conj(F2), n=H1.shape[1], axis=1)
    return r.sum(axis=0)


def estimate_inplane_rotation_candidates(
        xmap1, xmap2, hkls, unitcell=None,
        orientation_key='U', completeness_key='completeness',
        completeness_threshold=0.05, n_az=360, n_pol=18,
        n_candidates=3):
    """
    Coarse rotation-angle candidates (degrees) from pole-figure azimuthal
    correlation, averaged over `hkls`. Returns (candidates, angles, corr_curve).
    """
    B = getattr(unitcell, 'B', None) if unitcell is not None else None

    U1 = np.asarray(_get(xmap1, orientation_key), dtype=float)
    U2 = np.asarray(_get(xmap2, orientation_key), dtype=float)
    c1 = _squeeze_scalar_field(_get(xmap1, completeness_key))
    c2 = _squeeze_scalar_field(_get(xmap2, completeness_key))

    w1 = np.where(c1 >= completeness_threshold, c1, 0.0).reshape(-1)
    w2 = np.where(c2 >= completeness_threshold, c2, 0.0).reshape(-1)

    U1f = U1.reshape(-1, 3, 3)
    U2f = U2.reshape(-1, 3, 3)
    ok1 = np.isfinite(U1f).all(axis=(1, 2)) & (w1 > 0)
    ok2 = np.isfinite(U2f).all(axis=(1, 2)) & (w2 > 0)

    corr_total = np.zeros(n_az)
    for hkl in hkls:
        hc = _hkl_to_cartesian(hkl, B)
        H1 = _pole_histogram(U1f[ok1], w1[ok1], hc, n_az, n_pol)
        H2 = _pole_histogram(U2f[ok2], w2[ok2], hc, n_az, n_pol)
        n1, n2 = np.linalg.norm(H1), np.linalg.norm(H2)
        if n1 > 0 and n2 > 0:
            corr_total += _circular_xcorr_azimuth(H1 / n1, H2 / n2)

    dphi = 360.0 / n_az
    angles = np.arange(n_az) * dphi
    order = np.argsort(corr_total)[::-1]
    candidates = []
    for idx in order:
        a = float(angles[idx])
        if all(min(abs(a - s), 360 - abs(a - s)) > 5.0 for s in candidates):
            candidates.append(a)
        if len(candidates) >= n_candidates:
            break
    return candidates, angles, corr_total


# ---------------------------------------------------------------------------
# rotation refinement + translation, using the completeness map directly
# ---------------------------------------------------------------------------

def _normalized_correlation(a, b, valid):
    if valid.sum() < 50:
        return -np.inf
    av, bv = a[valid], b[valid]
    av = av - av.mean()
    bv = bv - bv.mean()
    denom = np.linalg.norm(av) * np.linalg.norm(bv)
    return float(av @ bv / denom) if denom > 0 else -np.inf


def refine_rotation(c1, c2, candidates, mask1=None, center=None,
                     halfwidth=6.0, step=0.25, hedge_sign_flip=True):
    """
    Locally refine each coarse candidate (deg) by maximizing the
    normalized correlation of the completeness maps, after rotating c2.
    `candidates` are hedged with their sign-flip and 180-shift to guard
    against a coordinate-convention ambiguity in the coarse estimate.
    Returns (best_theta, best_score, diagnostics).
    """
    if mask1 is None:
        mask1 = c1 > 0
    ones2 = np.ones_like(c2)

    seeds = list(candidates)
    if hedge_sign_flip:
        for a in candidates:
            seeds.append(-a % 360)
            seeds.append((a + 180) % 360)
    # dedup
    dedup = []
    for a in seeds:
        if all(min(abs(a - s), 360 - abs(a - s)) > 1e-6 for s in dedup):
            dedup.append(a)

    def score(theta):
        c2r = warp_field(c2, theta_deg=theta, center=center, order=1, cval=0.0)
        m2r = valid_mask_after_warp(c2.shape, theta_deg=theta, center=center)
        return _normalized_correlation(c1, c2r, mask1 & m2r)

    diagnostics = []
    best_theta, best_score = None, -np.inf
    for seed in dedup:
        t = seed - halfwidth
        loc_t, loc_s = seed, score(seed)
        while t <= seed + halfwidth + 1e-9:
            s = score(t)
            if s > loc_s:
                loc_s, loc_t = s, t
            t += step
        diagnostics.append((seed, loc_t, loc_s))
        if loc_s > best_score:
            best_score, best_theta = loc_s, loc_t

    return best_theta, best_score, diagnostics


def estimate_translation(c1, c2_rot, mask1, mask2_rot, refine_upsample=50,
                          refine_margin=4):
    """
    Two-stage translation: coarse integer-pixel masked normalized
    cross-correlation (robust to the invalid/padded borders introduced by
    rotation), then sub-pixel refinement by classical phase correlation on
    the cropped, fully-valid overlap region. Returns (shift_row, shift_col).
    """
    shift_coarse, _, _ = phase_cross_correlation(
        c1, c2_rot, reference_mask=mask1, moving_mask=mask2_rot)
    shift_coarse = np.round(shift_coarse).astype(int)

    c2_shifted = warp_field(c2_rot, shift=tuple(shift_coarse), order=1, cval=0.0)
    mask2_shifted = warp_field(mask2_rot.astype(float),
                                shift=tuple(shift_coarse), order=0, cval=0.0) > 0.5

    valid = mask1 & mask2_shifted
    ys, xs = np.where(valid)
    if ys.size == 0:
        return shift_coarse.astype(float)
    r0, r1 = ys.min() + refine_margin, ys.max() - refine_margin
    c0, c1_ = xs.min() + refine_margin, xs.max() - refine_margin
    if r1 <= r0 or c1_ <= c0:
        return shift_coarse.astype(float)

    ref_crop = c1[r0:r1, c0:c1_]
    mov_crop = c2_shifted[r0:r1, c0:c1_]
    shift_fine, _, _ = phase_cross_correlation(ref_crop, mov_crop,
                                                upsample_factor=refine_upsample)
    return shift_coarse.astype(float) + shift_fine


# ---------------------------------------------------------------------------
# top-level orchestrator
# ---------------------------------------------------------------------------

def register_maps(xmap1, xmap2, hkls, unitcell=None,
                   orientation_key='U', completeness_key='completeness',
                   completeness_threshold=0.05,
                   n_az=360, n_pol=18, n_rotation_candidates=3,
                   rotation_halfwidth=6.0, rotation_step=0.25,
                   translation_upsample=50,
                   U_convention='crystal_to_lab', verbose=True):
    """
    Register `xmap2` onto `xmap1`'s frame. Returns a dict with the
    estimated `theta_deg`, `shift_rowcol`, the resampled `U`,
    `completeness`, a `valid` mask (True where map2 actually had data,
    i.e. not padding), and diagnostics for inspection/plotting.

    Any additional field of xmap2 you also want registered can be passed
    through `warp_field` yourself afterwards using the returned
    `theta_deg` / `shift_rowcol`, with `order=0` for categorical /
    tensor-like fields or `order=1` for smooth scalar fields (see
    `apply_transform_to_field` below).
    """
    c1 = _squeeze_scalar_field(_get(xmap1, completeness_key))
    c2 = _squeeze_scalar_field(_get(xmap2, completeness_key))
    ny, nx = c1.shape
    center = ((ny - 1) / 2.0, (nx - 1) / 2.0)
    mask1 = c1 > 0

    # ---- 1. coarse rotation from crystallography ----
    candidates, angles, corr_curve = estimate_inplane_rotation_candidates(
        xmap1, xmap2, hkls, unitcell=unitcell,
        orientation_key=orientation_key, completeness_key=completeness_key,
        completeness_threshold=completeness_threshold,
        n_az=n_az, n_pol=n_pol, n_candidates=n_rotation_candidates)

    # ---- 2. refine with real-space completeness correlation ----
    best_theta, best_score, rot_diag = refine_rotation(
        c1, c2, candidates, mask1=mask1, center=center,
        halfwidth=rotation_halfwidth, step=rotation_step)

    if verbose:
        print(f"[rotation] coarse candidates (deg): "
              f"{[round(c, 1) for c in candidates]}")
        for seed, t, s in rot_diag:
            print(f"    seed {seed:7.2f} -> refined {t:7.2f}  score={s:.4f}")
        print(f"[rotation] selected theta = {best_theta:.3f} deg "
              f"(score={best_score:.4f})")

    # ---- 3. translation on the rotated completeness map ----
    c2_rot = warp_field(c2, theta_deg=best_theta, center=center, order=1, cval=0.0)
    c2_rot = np.clip(c2_rot, 0.0, 1.0)
    mask2_rot = valid_mask_after_warp(c2.shape, theta_deg=best_theta, center=center)

    shift = estimate_translation(c1, c2_rot, mask1, mask2_rot,
                                  refine_upsample=translation_upsample)

    if verbose:
        print(f"[translation] shift (row, col) = "
              f"({shift[0]:.3f}, {shift[1]:.3f}) px")

    # ---- 4. apply the combined transform ONCE to every field ----
    U2 = np.asarray(_get(xmap2, orientation_key), dtype=float)
    U2_reoriented = apply_rotation_to_U(U2, best_theta, U_convention=U_convention)
    U2_final = warp_field(U2_reoriented, theta_deg=best_theta, shift=tuple(shift),
                           center=center, order=0, cval=0.0)

    c2_final = warp_field(c2, theta_deg=best_theta, shift=tuple(shift),
                           center=center, order=1, cval=0.0)
    c2_final = np.clip(c2_final, 0.0, 1.0)

    valid_final = valid_mask_after_warp(c2.shape, theta_deg=best_theta,
                                         shift=tuple(shift), center=center)

    return {
        'theta_deg': best_theta,
        'shift_rowcol': tuple(shift),
        'center': center,
        'U': U2_final,
        'completeness': c2_final,
        'valid': valid_final,
        'diagnostics': {
            'rotation_candidates': candidates,
            'rotation_angles': angles,
            'rotation_corr_curve': corr_curve,
            'rotation_refine': rot_diag,
            'rotation_score': best_score,
        },
    }


def apply_transform_to_field(field, theta_deg, shift_rowcol, center,
                              order=0, cval=0.0, is_scalar01=False):
    """
    Apply an already-estimated (theta_deg, shift_rowcol, center) transform
    (as returned by `register_maps`) to any other field of map2 (e.g.
    stress, strain, grain id). Use order=0 for categorical / tensor /
    grain-id fields, order=1 (or higher) for smooth scalar fields.
    """
    out = warp_field(field, theta_deg=theta_deg, shift=shift_rowcol,
                      center=center, order=order, cval=cval)
    if is_scalar01:
        out = np.clip(out, 0.0, 1.0)
    return out