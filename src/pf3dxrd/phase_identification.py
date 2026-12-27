"""
Phase identification from the data, before phase mapping (notebook fp2a).

- d* pattern of the whole map, and a Le Bail / Pawley check of a list of
  candidate phases with rietx (refined cells, misfit regions).
- A sample mask on the pixel grid (threshold + convex hull, or drawn by hand, with
  ImageD11.nbGui.draw_mask), to drop the peaks located outside the sample or on its
  boundary before the fits and the clustering.
- Per-pixel d* histograms, features that do not depend on the pixel brightness,
  NMF and clustering of the pixels, and matching of each NMF pattern to the ring
  tables of candidate phases (crystal_structure.CS.compute_rings).

rietx and scikit-learn are optional dependencies, imported only where needed.
"""

import re
import numpy as np
import scipy.ndimage as ndi
import scipy.sparse

from pf3dxrd import utils


# ======================================================================
#                      SAMPLE MASK
# ======================================================================

def pixel_image(cf, weight='intensity', mask=None, nx=None, ny=None):
    """
    Map of the located peaks on the pixel grid (xi, yi), as an image for the sample mask.

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
        Peakfile with xi, yi (peak_mapping.add_pixel_labels).
    weight : {'intensity', 'count'}
        Sum of the Lorentz-corrected intensity, or number of peaks, per pixel.
    mask : ndarray of bool, optional
        Peak selection.
    nx, ny : int, optional
        Grid size. Default: largest xi, yi + 1. Use len(ds.ybinedges) to match the pixel map.

    Returns
    -------
    image : ndarray, shape (ny, nx)
        image[yi, xi]: plot with origin='lower' (sx right, sy up).
    """
    rows = cf.xyi >= 0 if mask is None else mask & (cf.xyi >= 0)
    nx = int(cf.xi.max()) + 1 if nx is None else nx
    ny = int(cf.yi.max()) + 1 if ny is None else ny
    w = utils.lorentz_intensity(cf, rows) if weight == 'intensity' else None
    img = np.bincount((cf.yi[rows] * nx + cf.xi[rows]).astype(int), weights=w, minlength=nx * ny)
    return img.reshape(ny, nx)


def sample_mask(image, manual_threshold=None, smooth=1.5, log=True, hull=True, erode=0, doplot=False):
    """
    Sample mask from a pixel image: smoothing, threshold (Otsu by default), largest
    connected region, holes filled, convex hull (optional), then erosion.

    The peaks wrongly located outside the sample make a noisy background; the
    smoothing and the largest-region step keep it out of the mask. To draw the mask
    by hand instead, use ImageD11.nbGui.draw_mask.InteractiveMask in the notebook,
    then erode_mask.

    Parameters
    ----------
    image : ndarray, shape (ny, nx)
        e.g. pixel_image(cf).
    manual_threshold : float, optional
        Threshold on the smoothed (and log) image. Default: Otsu.
    smooth : float
        Gaussian sigma (pixels) before the threshold. 0: none.
    log : bool
        Threshold log(1 + image).
    hull : bool
        Convex hull of the region (as ImageD11 threshold_mask). False keeps concave shapes.
    erode : int
        Number of boundary pixels removed at the end.
    doplot : bool

    Returns
    -------
    mask : ndarray of bool, shape (ny, nx)
    """
    from skimage.filters import threshold_otsu
    from skimage.morphology import convex_hull_image
    im = np.log1p(image) if log else np.asarray(image, float)
    if smooth > 0:
        im = ndi.gaussian_filter(im, smooth)
    thr = threshold_otsu(im) if manual_threshold is None else manual_threshold
    lab, n = ndi.label(im > thr)
    if n == 0:
        raise ValueError('empty mask: lower the threshold')
    mask = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    mask = ndi.binary_fill_holes(mask)
    if hull:
        mask = convex_hull_image(mask)
    mask = erode_mask(mask, erode)
    if doplot:
        from ImageD11.nbGui.draw_mask import plot_mask_result
        plot_mask_result(image, mask)
    return mask


def draw_mask(image, log=True):
    """
    Draw the sample mask by hand (polygon; press Enter to finish), with ImageD11.nbGui.draw_mask.

    Needs an interactive matplotlib backend (%matplotlib ipympl). In the next cell:
    mask = erode_mask(masker.get_mask(), erode).

    Parameters
    ----------
    image : ndarray, shape (ny, nx)
        e.g. pixel_image(cf).
    log : bool
        Show log(1 + image).

    Returns
    -------
    masker : ImageD11.nbGui.draw_mask.InteractiveMask
    """
    from ImageD11.nbGui.draw_mask import InteractiveMask
    return InteractiveMask(np.log1p(image) if log else image)


def erode_mask(mask, erode=1):
    """Remove `erode` pixels at the boundary of a bool mask."""
    if erode > 0:
        mask = ndi.binary_erosion(mask, iterations=erode)
    return mask


def peaks_in_mask(cf, mask):
    """
    Bool peak selection: located peaks whose pixel (xi, yi) is in the sample mask.

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
        Peakfile with xi, yi, xyi.
    mask : ndarray of bool, shape (ny, nx)
        mask[yi, xi], as returned by sample_mask.
    """
    sel = cf.xyi >= 0
    xi, yi = cf.xi.astype(int), cf.yi.astype(int)
    inside = (xi >= 0) & (yi >= 0) & (xi < mask.shape[1]) & (yi < mask.shape[0])
    sel &= inside
    sel[sel] = mask[yi[sel], xi[sel]]
    return sel


# ======================================================================
#                      d* PATTERN OF THE WHOLE MAP
# ======================================================================

def dstar_pattern(cf, step=0.0002, dsmin=None, dsmax=None, mask=None, col='ds'):
    """
    Lorentz-corrected intensity histogram of the peaks along d* (or two-theta).

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
        Peakfile with tth, eta, ds (geometry from the Friedel pairs) and sum_intensity.
    step : float
        Bin width, in the unit of `col`.
    dsmin, dsmax : float, optional
        Range. Default: range of the selected peaks.
    mask : ndarray of bool, optional
        Peak selection (e.g. located peaks, cf.xyi >= 0).
    col : str
        'ds' (1/Angstrom) or 'tth' (deg).

    Returns
    -------
    x, y : ndarray
        Bin centres and summed intensity.
    """
    rows = np.ones(cf.nrows, bool) if mask is None else mask
    v = cf.getcolumn(col)[rows]
    w = utils.lorentz_intensity(cf, rows)
    lo = np.nanmin(v) if dsmin is None else dsmin
    hi = np.nanmax(v) if dsmax is None else dsmax
    edges = np.arange(lo, hi + step, step)
    y, _ = np.histogram(v, edges, weights=w)
    return 0.5 * (edges[1:] + edges[:-1]), y


def pawley_check(tth, y, wl, cif_files, names=None, tth_limits=None, plot_path=None):
    """
    Pawley fit (intensities free) of a two-theta pattern with candidate phases (rietx).

    Spot intensities are not powder-like, so only cells, zero shift, profile and
    background are meaningful. Use it to check that the candidate list explains
    the pattern (misfit regions in the report) and to refine the cells.

    Parameters
    ----------
    tth, y : ndarray
        Pattern, e.g. from dstar_pattern(cf, col='tth', step=0.004).
    wl : float
        Wavelength (Angstrom).
    cif_files : list of str
    names : list of str, optional
        Phase names (default: cif file names).
    tth_limits : (float, float), optional
    plot_path : str, optional
        Save the obs / calc / difference plot.

    Returns
    -------
    cells : dict
        {name: {'a': value, ...}} refined cell parameters.
    result : rietx RefinementResult
    report : str
        rietx fit report (Rwp, misfit regions, unmatched peaks).
    """
    import rietx as rx
    names = names or [re.sub(r'\.cif$', '', f.split('/')[-1]) for f in cif_files]
    y = np.asarray(y, float)
    y = y / y.max() * 1e5
    data = rx.PatternData(two_theta=list(map(float, tth)), intensity=list(y),
                          sigma=list(np.sqrt(y + 1e-3 * y.max())))
    phases = []
    for f, n in zip(cif_files, names):
        for ph in rx.Structure.from_cif(f).phases:
            ph.name = n
            for a in ph.atoms:   # e.g. 'Fe(tet)', 'Fe2.5+': element symbol only (no effect on a Pawley fit)
                a.species = re.match(r'[A-Z][a-z]?', a.species).group(0)
            phases.append(ph)
    ref = rx.Refinement(rx.Structure(phases=phases), rx.Instrument.debye_scherrer(wavelength=wl))
    res = ref.fit(data, mode='pawley', two_theta_limits=tth_limits)
    cells = {n: {} for n in names}
    for prm in res.parameters:
        if '.cell.' in prm.path and prm.vary:
            i, k = int(prm.path.split('.')[1]), prm.path.split('.')[-1]
            cells[names[i]][k] = prm.value
    if plot_path:
        res.plot(path=plot_path)
    return cells, res, str(rx.build_report(res))


# ======================================================================
#                      PIXEL FEATURES AND CLUSTERING
# ======================================================================

def pixel_dstar_matrix(cf, edges, mask=None, nx=None, ny=None):
    """
    Per-pixel histograms along d*: peak counts and Lorentz-corrected intensity.

    Parameters
    ----------
    cf : ImageD11.columnfile.columnfile
        Peakfile with xi, yi (peak_mapping.add_pixel_labels) and ds.
    edges : ndarray
        d* bin edges.
    mask : ndarray of bool, optional
        Peak selection. Default: located peaks (xyi >= 0).
    nx, ny : int, optional
        Grid size. Default: largest xi, yi + 1. Use len(ds.ybinedges) to match the pixel map.

    Returns
    -------
    counts, inten : ndarray, shape (ny * nx, nbins)
        Row of pixel (xi, yi) = yi * nx + xi.
    nx, ny : int
    """
    rows = (cf.xyi >= 0) if mask is None else mask & (cf.xyi >= 0)
    xi, yi = cf.xi[rows].astype(int), cf.yi[rows].astype(int)
    nx = int(cf.xi.max()) + 1 if nx is None else nx
    ny = int(cf.yi.max()) + 1 if ny is None else ny
    b = np.digitize(cf.ds[rows], edges) - 1
    ok = (b >= 0) & (b < len(edges) - 1)
    px = (yi * nx + xi)[ok]
    shape = (nx * ny, len(edges) - 1)
    counts = scipy.sparse.coo_matrix((np.ones(ok.sum(), np.float32), (px, b[ok])), shape=shape).toarray()
    inten = scipy.sparse.coo_matrix((utils.lorentz_intensity(cf, rows)[ok].astype(np.float32), (px, b[ok])),
                                    shape=shape).toarray()
    return counts, inten, nx, ny


def kernel_sum(a, nx, ny, kernel_size=3):
    """Sum of the rows of `a` over a kernel_size x kernel_size neighbourhood on the pixel grid."""
    if kernel_size <= 1:
        return a
    nb = a.shape[1]
    s = ndi.uniform_filter(a.reshape(ny, nx, nb), size=(kernel_size, kernel_size, 1), mode='constant')
    return s.reshape(-1, nb) * kernel_size ** 2


def occupancy_features(counts, smooth=3, idf_floor=0.01):
    """
    Pixel features that ignore brightness but keep weak phases.

    log(1 + peak count) per d* bin, smoothed along d*, weighted by how rare each
    bin is over the map (bins shared by most pixels weigh less, as in tf-idf), then
    scaled to unit length. A weak and a strong grain of the same phase get similar
    vectors; a few peaks on the rings of another phase move a pixel away.

    Parameters
    ----------
    counts : ndarray, shape (npixels, nbins)
        Peak counts per pixel (or kernel) and d* bin.
    smooth : int
        Smoothing width along d* (bins).
    idf_floor : float
        Floor added to the bin occupancy in the weight log(1 / (occupancy + floor)).

    Returns
    -------
    F : ndarray, shape (npixels, nbins)
    idf : ndarray, shape (nbins,)
    """
    F = np.log1p(counts)
    if smooth > 1:
        F = ndi.uniform_filter1d(F, smooth, axis=1)
    occ = (F > 0.5).mean(axis=0)
    idf = np.log(1 / (occ + idf_floor))
    F = F * idf
    F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    return F, idf


def nmf_components(F, n_components, random_state=0, max_iter=800):
    """
    Non-negative matrix factorisation F ~ W H (scikit-learn).

    Returns
    -------
    W : ndarray, shape (npixels, n_components)
        Weight of each component in each pixel.
    H : ndarray, shape (n_components, nbins)
        Component patterns along d* (feature space; divide by idf to compare with rings).
    """
    from sklearn.decomposition import NMF
    nmf = NMF(n_components=n_components, init='nndsvda', max_iter=max_iter, random_state=random_state)
    W = nmf.fit_transform(F)
    return W, nmf.components_


def cluster_pixels(W, n_clusters, random_state=0):
    """k-means labels of the pixels on their normalised NMF weights."""
    from sklearn.cluster import KMeans
    Wn = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    return KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state).fit_predict(Wn)


def ring_comb(cs, centres, ds_tol=0.0013, Imin=0.02, active_only=False):
    """
    Unit-length comb of the rings of phase `cs` on the d* grid `centres`.

    Gaussian of sigma ds_tol / 2 at each ring with I >= Imin (needs cs.rings,
    see CS.compute_rings).
    """
    r = cs.rings
    sel = r['I'] >= Imin
    if active_only:
        sel &= r['active']
    c = np.zeros(len(centres))
    for d in r['ds'][sel]:
        c += np.exp(-0.5 * ((centres - d) / (ds_tol / 2)) ** 2)
    return c / max(np.linalg.norm(c), 1e-12)


def match_patterns(H, centres, phases, ds_tol=0.0013, Imin=0.02, idf=None):
    """
    Cosine similarity of each component pattern with the ring comb of each phase.

    Parameters
    ----------
    H : ndarray, shape (ncomp, nbins)
    centres : ndarray
        d* bin centres.
    phases : list of crystal_structure.CS
        With ring tables.
    idf : ndarray, optional
        Bin weights used in the features; divided out before the comparison.

    Returns
    -------
    S : ndarray, shape (ncomp, nphases)
    """
    combs = np.array([ring_comb(cs, centres, ds_tol, Imin) for cs in phases])
    h = H / idf if idf is not None else H
    h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    return h @ combs.T


def ring_completeness(counts_or_inten, centres, phases, ds_tol=0.0013, Imin=0.02):
    """
    Fraction of each pixel's intensity (or peak count) within ds_tol of the rings of each phase.

    Vectorised, for comparison with the unsupervised results.

    Returns
    -------
    C : ndarray, shape (npixels, nphases)
    """
    tot = np.maximum(counts_or_inten.sum(axis=1), 1e-12)
    out = []
    for cs in phases:
        r = cs.rings
        m = np.zeros(len(centres), bool)
        for d in r['ds'][r['I'] >= Imin]:
            m |= np.abs(centres - d) < ds_tol
        out.append(counts_or_inten[:, m].sum(axis=1) / tot)
    return np.array(out).T


def ring_bins(centres, phases, ds_tol=0.0013, top=None, active_only=True, unique_only=False):
    """
    d* bins near the selected rings of the candidate phases, to build the features on.

    Restricting the features to chosen rings (e.g. the strongest rings of each
    phase, or the rings no other phase has) keeps the phases with many rings
    (feldspars) from leaking into the others.

    Parameters
    ----------
    centres : ndarray
        d* bin centres.
    phases : list of crystal_structure.CS
        With ring tables (CS.compute_rings).
    ds_tol : float
        Half-width around each ring.
    top : int, optional
        Only the `top` strongest rings of each phase (among the active ones).
    active_only : bool
        Only the active rings (CS.select_rings).
    unique_only : bool
        Only rings with no ring of another phase within ds_tol.

    Returns
    -------
    keep : ndarray of bool, shape (nbins,)
    per_phase : dict
        {phase name: d* of the rings used}.
    """
    used = {}
    for cs in phases:
        r = cs.rings
        sel = r['active'].copy() if active_only else np.ones(len(r['ds']), bool)
        if top is not None:
            order = np.argsort(-r['I'] + (~sel) * 10)   # strongest active first
            sel = np.zeros_like(sel)
            sel[order[:top]] = True
            sel &= r['active'] if active_only else True
        used[cs.name] = r['ds'][sel]
    if unique_only:
        for cs in phases:
            others = np.concatenate([cs2.rings['ds'] for cs2 in phases if cs2 is not cs]) \
                if len(phases) > 1 else np.array([])
            d = used[cs.name]
            if len(others):
                d = d[np.min(np.abs(d[:, None] - others[None, :]), axis=1) > ds_tol]
            used[cs.name] = d
    keep = np.zeros(len(centres), bool)
    for d in used.values():
        for x in d:
            keep |= np.abs(centres - x) < ds_tol
    return keep, used


def scan_ncomponents(F, ks, centres, phases, idf=None, ds_tol=0.0013, random_state=0):
    """
    NMF for several numbers of components; each component labelled by its best-matching phase.

    Parameters
    ----------
    F : ndarray
        Features (occupancy_features).
    ks : list of int
        Numbers of components to try.
    centres, phases, idf, ds_tol
        As in match_patterns (centres restricted to the feature bins).

    Returns
    -------
    dict
        {k: dict(W, H, S, component_phase, pixel_phase)}. pixel_phase is the index
        (in `phases`) of the best-matching phase of the dominant component of each pixel.
    """
    out = {}
    for k in ks:
        W, H = nmf_components(F, k, random_state=random_state)
        S = match_patterns(H, centres, phases, ds_tol=ds_tol, idf=idf)
        comp_phase = S.argmax(axis=1)
        out[k] = dict(W=W, H=H, S=S, component_phase=comp_phase, pixel_phase=comp_phase[W.argmax(axis=1)])
    return out


# ======================================================================
#              EXPLORING PIXELS WITHOUT A PHASE LIST
# ======================================================================
# Pixel clusters are mostly grains: a pixel sees only part of the reflections of
# its grain, so grains of the same phase sit apart in feature space. The phases
# appear one level up, when the clusters are merged by their pooled patterns.

def embed_pixels(F, n_pca=30, n_neighbors=30, min_dist=0.05, random_state=0):
    """
    2D map of the pixel features: PCA to n_pca dimensions, then UMAP (umap-learn).

    Returns
    -------
    E : ndarray, shape (npixels, 2)
        UMAP coordinates.
    P : ndarray, shape (npixels, n_pca)
        PCA coordinates.
    pca : sklearn PCA (explained_variance_ratio_ for the variance curve)
    """
    from sklearn.decomposition import PCA
    import umap
    pca = PCA(n_components=n_pca, random_state=random_state).fit(F)
    P = pca.transform(F)
    E = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=random_state).fit_transform(P)
    return E, P, pca


def cluster_embedding(E, min_cluster_size=60, min_samples=10):
    """
    HDBSCAN clusters of the embedded pixels (number of clusters not fixed).

    Returns
    -------
    labels : ndarray of int
        Cluster of each pixel, -1 for pixels in no cluster.
    probabilities : ndarray
        Membership strength (1 = core pixel).
    """
    from sklearn.cluster import HDBSCAN
    hd = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples).fit(E)
    return hd.labels_, hd.probabilities_


def pooled_patterns(hist, labels, probabilities=None, pmin=0.5):
    """Sum of the d* histograms (counts or intensity) of the core pixels of each cluster."""
    core = np.ones(len(labels), bool) if probabilities is None else probabilities > pmin
    return np.array([hist[(labels == l) & core].sum(axis=0) for l in range(labels.max() + 1)])


def enrichment(pooled, reference, smooth=3):
    """
    What a pooled pattern holds more of than the whole sample: max(0, log(p / q)).

    Every pixel also holds peaks of the other phases (mislocated or shared rings),
    so raw pooled patterns look alike; the enrichment keeps the specific rings.
    p and q are the smoothed, normalised pattern and reference (e.g. sum over all pixels).
    """
    p = ndi.uniform_filter1d(np.asarray(pooled, float), smooth, axis=-1) + 0.5
    q = ndi.uniform_filter1d(np.asarray(reference, float), smooth) + 0.5
    return np.maximum(np.log((p / p.sum(axis=-1, keepdims=True)) / (q / q.sum())), 0)


def merge_clusters(G, method='average'):
    """
    Hierarchical merging of clusters by cosine distance of their (enrichment) patterns.

    Returns
    -------
    Z : linkage matrix (scipy.cluster.hierarchy.dendrogram(Z) to plot)
    ngroups, heights : ndarray
        Merge distance when going from ngroups to ngroups - 1 groups. A large
        relative drop suggests the number of distinct phases.
    """
    from scipy.cluster.hierarchy import linkage
    G = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
    Z = linkage(G, method=method, metric='cosine')
    heights = Z[::-1, 2]
    return Z, np.arange(2, len(heights) + 2), heights


# ----------------------------------------------------------------------
# Ring co-occurrence: group the rings, not the pixels.
# Two grains of the same phase light up different subsets of its rings, but
# over many pixels, rings of one phase are seen together more often than
# rings of different phases. Grouping rings by co-occurrence gives one ring
# list (comb) per phase, independent of grain orientation.

def data_rings(counts, centres, prominence=0.5, smooth=3, quantile=None, nx=None, ny=None, kernel_size=3):
    """
    Ring positions found in the data.

    quantile=None: peaks of the summed d* histogram. Rings of minor phases
    (e.g. 1 % of the pixels) are then barely above background and are missed.
    quantile=0.99: peaks of the 99th percentile over pixels of the normalised
    kernel-pooled patterns (needs nx, ny), i.e. rings strong somewhere in the
    sample, even if rare. Use this to catch minor phases.
    prominence is relative to the median of the curve that is searched.
    Returns the bin indices of the rings and their d* values.
    """
    from scipy.signal import find_peaks
    counts = np.asarray(counts)
    if quantile is None:
        curve = counts.sum(axis=0).astype(float)
    else:
        c = kernel_sum(counts, nx, ny, kernel_size).astype(float) if nx is not None else counts.astype(float)
        c = c[c.sum(axis=1) > 0]
        curve = np.quantile(c / c.sum(axis=1, keepdims=True), quantile, axis=0)
    g = ndi.uniform_filter1d(curve, smooth)
    pk, _ = find_peaks(g, prominence=np.median(g) * prominence, distance=2)
    return pk, np.asarray(centres)[pk]


def ring_hits(counts, ring_bins, halfwidth=1, strong=None):
    """
    Boolean (npixels, nrings): which rings each pixel sees.

    strong=None: at least one peak within +-halfwidth bins of the ring.
    strong=f: the ring holds more than f times the pixel's median count per ring
    (+1). In dense patterns (feldspars) nearly every ring position gets a stray
    peak, which hides minor phases; strong=5 keeps only the rings that stand out
    in the pixel, so the rings of a minor phase co-occur clearly.
    """
    n = counts.shape[1]
    W = np.stack([counts[:, max(p - halfwidth, 0):min(p + halfwidth + 1, n)].sum(axis=1)
                  for p in ring_bins], axis=1)
    if strong is None:
        return W > 0
    return W > strong * (np.median(W, axis=1, keepdims=True) + 1)


def ring_cooccurrence(H, min_rings=5):  # use min_rings=3 with strong hits
    """
    Pointwise mutual information between rings: log(P(i and j) / (P(i) P(j))).

    > 0: rings seen together in the same pixels more often than by chance.
    Pixels hitting fewer than min_rings rings are ignored.
    """
    H = H[H.sum(axis=1) >= min_rings]
    f = H.mean(axis=0)
    co = (H.T.astype(float) @ H) / len(H)
    pmi = np.log(np.maximum(co, 1e-9) / np.maximum(np.outer(f, f), 1e-12))
    np.fill_diagonal(pmi, 0)
    return pmi


def group_rings(pmi, n_groups, nev=12, random_state=0):
    """
    Spectral clustering of the rings into n_groups (candidate phases).

    Returns
    -------
    groups : ndarray of int, group of each ring
    eigenvalues : ndarray
        First nev eigenvalues of the normalised Laplacian of the positive PMI
        graph. A jump after the k-th value suggests k ring groups (phases).
    """
    from sklearn.cluster import SpectralClustering
    A = np.exp(np.clip(pmi, -3, 3))
    np.fill_diagonal(A, 0)
    groups = SpectralClustering(n_groups, affinity='precomputed', random_state=random_state).fit(A).labels_
    P = np.maximum(pmi, 0)
    d = 1 / np.sqrt(P.sum(axis=1) + 1e-9)
    ev = np.sort(np.linalg.eigvalsh(np.eye(len(P)) - d[:, None] * P * d[None, :]))[:nev]
    return groups, ev


def ring_group_scores(H, groups):
    """Fraction of the rings of each group hit by each pixel, shape (npixels, ngroups). argmax = first-guess label."""
    return np.stack([H[:, groups == g].mean(axis=1) for g in range(groups.max() + 1)], axis=1)


def choose_n_groups(eigenvalues, kmax=10):
    """
    Number of ring groups from the largest jump between consecutive eigenvalues
    (eigengap heuristic), among the first kmax. Counts the major phases only:
    minor phases appear as small extra groups at larger k (see scan_ring_groups).
    """
    ev = np.asarray(eigenvalues)[:kmax + 1]
    return int(np.argmax(np.diff(ev)) + 1)


def scan_ring_groups(pmi, ks, H=None, random_state=0):
    """
    Ring groups for several numbers of groups, to spot minor phases.

    A minor phase shows up, as k grows, as a small group of rings that stays
    together and that few pixels hit strongly.

    Parameters
    ----------
    pmi : ndarray
        ring_cooccurrence output.
    ks : iterable of int
    H : ndarray of bool, optional
        ring_hits output (pixels x rings), to count the pixels that hit >= 3 rings of each group.

    Returns
    -------
    out : dict
        {k: {'groups': ndarray, 'sizes': ndarray, 'npix': ndarray or None}}
    """
    out = {}
    for k in ks:
        g, _ = group_rings(pmi, k, random_state=random_state)
        npix = None if H is None else np.array([(H[:, g == c].sum(axis=1) >= 3).sum() for c in range(k)])
        out[k] = {'groups': g, 'sizes': np.bincount(g, minlength=k), 'npix': npix}
    return out


def match_ring_groups(ring_ds, groups, phases, ds_tol=0.0013, Imin=0.01):
    """
    Fraction of the rings of each group explained by each candidate phase.

    Parameters
    ----------
    ring_ds : ndarray
        d* of the rings found in the data (data_rings).
    groups : ndarray of int
        group_rings output.
    phases : list of crystal_structure.CS
        With a ring table (CS.compute_rings).
    ds_tol : float
        d* tolerance.
    Imin : float
        Only the phase's rings with I >= Imin (relative to its strongest) count.

    Returns
    -------
    M : ndarray, shape (ngroups, nphases)
        M[g, p] = fraction of the rings of group g within ds_tol of a ring of phase p.
    unique : ndarray, shape (ngroups, nphases)
        Same, counting only rings that match phase p and no other candidate.
    """
    ring_ds = np.asarray(ring_ds)
    hit = np.array([np.min(np.abs(ring_ds[:, None] - p.rings['ds'][p.rings['I'] >= Imin][None]), axis=1) <= ds_tol
                    for p in phases])                         # (nphases, nrings)
    only = hit & (hit.sum(axis=0) == 1)
    ng = groups.max() + 1
    M = np.array([hit[:, groups == g].mean(axis=1) for g in range(ng)])
    U = np.array([only[:, groups == g].mean(axis=1) for g in range(ng)])
    return M, U


def best_pixels(scores, H, groups, group, n=20):
    """
    Pixels that best represent a ring group: highest score, then most rings hit.
    Their summed d* pattern is the input for indexing an unknown phase.

    Returns the pixel indices (row of the pixel x d* matrices), best first.
    """
    nh = H[:, groups == group].sum(axis=1)
    order = np.lexsort((-nh, -scores[:, group]))
    return order[:n]


# ======================================================================
#                      INTERACTIVE WIDGETS (notebooks)
# ======================================================================

class RingSelector:
    """
    Interactive ring selection for a list of phases (ipywidgets + matplotlib).

    One tab per phase lists its strongest rings (hkl, d*, d, multiplicity, I)
    with a checkbox each, bound to cs.rings['active']. Below, the d* histogram
    of the data shows a band of +-ds_tol around each active ring, coloured by
    phase; where bands of two phases overlap, the overlap is filled in grey.
    The figure is redrawn on every change. Needs %matplotlib ipympl.

    Parameters
    ----------
    phases : list of crystal_structure.CS
        With a ring table (CS.compute_rings).
    ds, y : ndarray
        Data d* histogram (bin centres, values), e.g. dstar_pattern(cf).
    ds_tol : float
        d* tolerance (band half-width).
    nshow : int
        Rings listed per phase (strongest first).
    colors : list, optional
        One colour per phase (default: cs.color if set, else tab10).
    log : bool
        Log scale for the histogram y axis (default linear). Switch it with the
        'log y' checkbox above the tabs, or set_log(True / False).
    """

    def __init__(self, phases, ds, y, ds_tol=0.0013, nshow=40, colors=None, log=False):
        import ipywidgets as w
        import matplotlib.pyplot as plt
        self.phases, self.ds, self.y, self.ds_tol, self.log = list(phases), ds, y, ds_tol, log
        tab10 = plt.cm.tab10.colors
        self.colors = colors or [getattr(p, 'color', None) or tab10[i % 10] for i, p in enumerate(self.phases)]
        self.boxes = []
        tabs = []
        for i, p in enumerate(self.phases):
            r = p.rings
            order = np.argsort(r['rank'])[:nshow]
            boxes = []
            for j in order:
                desc = (f"{r['hkl'][j]:<14} d*={r['ds'][j]:.4f}  d={r['d'][j]:.4f}  "
                        f"m={int(r['mult'][j]):<3} I={r['I'][j]:.3f}")
                cb = w.Checkbox(value=bool(r['active'][j]), description=desc, indent=False,
                                layout=w.Layout(width='auto'), style={'description_width': 'initial'})
                cb.observe(self._make_cb(i, j), names='value')
                boxes.append(cb)
            self.boxes.append((order, boxes))
            topn = w.BoundedIntText(value=min(10, len(order)), min=0, max=len(r['ds']), description='top N',
                                    layout=w.Layout(width='150px'))
            b_top = w.Button(description='keep top N')
            b_all = w.Button(description='all')
            b_none = w.Button(description='none')
            b_top.on_click(lambda _, i=i, t=topn: self._set(i, top=t.value))
            b_all.on_click(lambda _, i=i: self._set(i, value=True))
            b_none.on_click(lambda _, i=i: self._set(i, value=False))
            lst = w.VBox(boxes, layout=w.Layout(max_height='300px', overflow='auto'))
            tabs.append(w.VBox([w.HBox([topn, b_top, b_all, b_none]), lst]))
        self.tab = w.Tab(children=tabs)
        for i, p in enumerate(self.phases):
            self.tab.set_title(i, p.name)
        self.fig, self.ax = plt.subplots(figsize=(10, 4), layout='constrained')
        self._busy = False
        self.draw()
        self.logbox = w.Checkbox(value=bool(log), description='log y', indent=False)
        self.logbox.observe(lambda change: self.set_log(change['new']), names='value')
        self.widget = w.VBox([self.logbox, self.tab])

    def set_log(self, log=True):
        """Log (True) or linear (False) y axis for the histogram."""
        self.log = bool(log)
        if hasattr(self, 'logbox') and self.logbox.value != self.log:
            self.logbox.value = self.log   # calls set_log again, which then only redraws
            return
        self.draw()

    def _make_cb(self, i, j):
        def cb(change):
            self.phases[i].rings['active'][j] = change['new']
            if not self._busy:
                self.draw()
        return cb

    def _set(self, i, value=None, top=None):
        r = self.phases[i].rings
        if top is not None:
            r['active'][:] = r['rank'] < top
        else:
            r['active'][:] = value
        self._busy = True
        order, boxes = self.boxes[i]
        for j, cb in zip(order, boxes):
            cb.value = bool(r['active'][j])
        self._busy = False
        self.draw()

    def bands(self, i):
        """(lo, hi) d* intervals of the active rings of phase i."""
        d = self.phases[i].active_ds()
        return np.stack([d - self.ds_tol, d + self.ds_tol], axis=1) if len(d) else np.zeros((0, 2))

    def overlaps(self):
        """d* intervals where active rings of two different phases overlap."""
        out = []
        b = [self.bands(i) for i in range(len(self.phases))]
        for i in range(len(b)):
            for k in range(i + 1, len(b)):
                for lo1, hi1 in b[i]:
                    m = (b[k][:, 0] < hi1) & (b[k][:, 1] > lo1)
                    for lo2, hi2 in b[k][m]:
                        out.append((max(lo1, lo2), min(hi1, hi2)))
        return out

    def draw(self):
        ax = self.ax
        xl = ax.get_xlim() if ax.lines else None
        ax.clear()
        ax.plot(self.ds, self.y, 'k-', lw=0.6)
        for i, p in enumerate(self.phases):
            for lo, hi in self.bands(i):
                ax.axvspan(lo, hi, color=self.colors[i], alpha=0.35, lw=0)
            ax.plot([], [], color=self.colors[i], lw=6, alpha=0.5,
                    label=f'{p.name} ({int(p.rings["active"].sum())} rings)')
        ov = self.overlaps()
        for lo, hi in ov:
            ax.axvspan(lo, hi, facecolor='0.3', alpha=0.6, lw=0)
        if ov:
            ax.plot([], [], color='0.3', lw=6, alpha=0.6, label=f'overlap ({len(ov)})')
        if self.log:
            ax.set_yscale('log')
        ax.set_xlabel('d* (1/Angstrom)')
        ax.set_ylabel('Lorentz-corrected intensity')
        ax.legend(loc='upper right', fontsize=8)
        if xl is not None:
            ax.set_xlim(xl)
        self.fig.canvas.draw_idle()

    def _ipython_display_(self):
        from IPython.display import display
        display(self.widget)
        display(self.fig.canvas if hasattr(self.fig.canvas, '_repr_mimebundle_') else self.fig)
