"""Scoring v2: physically grounded XRD similarity for candidate screening.

Replaces the legacy binary-window peak matching (xrd.XRDComparator) with a
one-to-one assignment of discrete diffraction sticks in Q-space, where a
relative lattice error produces a constant relative shift instead of the
tan(theta)-growing 2-theta shift a fixed angular window cannot represent.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, percentile_filter
from scipy.optimize import linear_sum_assignment, minimize_scalar
from scipy.signal import find_peaks

CU_KA1 = 1.540598
CU_KA2 = 1.544426
KA2_RATIO = 0.5


def q_of_twotheta(twotheta_deg, wavelength):
    """Momentum transfer Q = 4 pi sin(theta) / lambda for 2-theta in degrees."""
    return 4.0 * np.pi * np.sin(np.radians(np.asarray(twotheta_deg, dtype=float) / 2.0)) / wavelength


class PeakScorer:
    """One-to-one stick matching in Q-space with a continuous position kernel.

        S = sum_matched sqrt(Ie_i * It_j) * k_ij / (sqrt(sum Ie) * sqrt(sum It))
        k(dQ) = exp(-dQ^2 / 2 tau(Q)^2),  tau(Q)^2 = (pos_tol_rel * Q)^2 + tau_inst^2

    Cauchy-Schwarz bounds S in [0, 1]; S = 1 only for coinciding positions AND
    proportional intensities. Unmatched intensity on either side sits in the
    denominator but never the numerator, so spurious or missing reflections
    lower the score without extra bookkeeping.
    """

    def __init__(self, wavelength=CU_KA1, pos_tol_rel=0.003, pos_tol_inst_deg=0.02,
                 kernel_floor=0.01):
        self.wavelength = wavelength
        self.pos_tol_rel = pos_tol_rel
        self.pos_tol_inst_deg = pos_tol_inst_deg
        self.kernel_floor = kernel_floor

    def _tau_inst_q(self, twotheta_deg):
        # dQ/d(2theta) = (2 pi / lambda) cos(theta): convert the instrumental
        # 2-theta tolerance into Q units at each peak's own angle.
        theta = np.radians(np.asarray(twotheta_deg, dtype=float) / 2.0)
        return (2.0 * np.pi / self.wavelength) * np.cos(theta) * np.radians(self.pos_tol_inst_deg)

    def prepare_exp(self, exp_twotheta, exp_intensity):
        """Precompute the experimental side once per screening run."""
        q = q_of_twotheta(exp_twotheta, self.wavelength)
        tau = np.sqrt((self.pos_tol_rel * q) ** 2 + self._tau_inst_q(exp_twotheta) ** 2)
        return {"q": q, "intensity": np.asarray(exp_intensity, dtype=float), "tau": tau}

    def score_prepared(self, exp, theo_q, theo_intensity):
        qe, ie, tau = exp["q"], exp["intensity"], exp["tau"]
        qt = np.asarray(theo_q, dtype=float)
        it = np.asarray(theo_intensity, dtype=float)
        if len(qe) == 0 or len(qt) == 0 or ie.sum() <= 0 or it.sum() <= 0:
            return 0.0

        dq = qe[:, None] - qt[None, :]
        kernel = np.exp(-0.5 * (dq / tau[:, None]) ** 2)
        kernel[kernel < self.kernel_floor] = 0.0
        gain = np.sqrt(np.outer(ie, it)) * kernel

        rows, cols = linear_sum_assignment(gain, maximize=True)
        numerator = gain[rows, cols].sum()
        denominator = np.sqrt(ie.sum()) * np.sqrt(it.sum())
        return float(numerator / denominator)

    def score(self, exp_twotheta, exp_intensity, theo_twotheta, theo_intensity):
        exp = self.prepare_exp(exp_twotheta, exp_intensity)
        return self.score_prepared(exp, q_of_twotheta(theo_twotheta, self.wavelength),
                                   theo_intensity)


class ProfileScorer:
    """Weighted-profile Rwp with an analytically refined scale factor.

    Compares background-subtracted observed counts against c * calc + a low-order
    Chebyshev residual background, both refined in one weighted linear least
    squares, with Poisson counting weights w = 1/max(raw, 1) taken from the RAW
    counts. With the scale free, Rwp <= 1 (c = 0 recovers the trivial fit), so
    1 - Rwp is a natural [0, 1] profile score with no max-normalization: the
    single strongest reflection can no longer hold the whole score hostage.
    """

    def __init__(self, n_cheb=4):
        self.n_cheb = n_cheb

    def rwp(self, net_counts, raw_counts, calc_profile):
        y = np.clip(np.asarray(net_counts, dtype=float), 0.0, None)
        raw = np.asarray(raw_counts, dtype=float)
        calc = np.asarray(calc_profile, dtype=float)
        w = 1.0 / np.maximum(raw, 1.0)

        denom = float((w * y * y).sum())
        if denom <= 0.0:
            return 1.0

        columns = []
        if calc.sum() > 0.0:
            columns.append(calc)
        if self.n_cheb > 0:
            x = np.linspace(-1.0, 1.0, len(y))
            cheb = np.polynomial.chebyshev.chebvander(x, self.n_cheb - 1)
            columns.extend(cheb.T)
        if not columns:
            return 1.0

        design = np.column_stack(columns)
        sqrt_w = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(design * sqrt_w[:, None], y * sqrt_w, rcond=None)
        if calc.sum() > 0.0 and coef[0] <= 0.0:
            # A negative scale means anti-correlation; the honest fit is "no match".
            return self.rwp(y, raw, np.zeros_like(y))

        residual = y - design @ coef
        return float(min(1.0, np.sqrt((w * residual ** 2).sum() / denom)))

    def score(self, net_counts, raw_counts, calc_profile):
        return 1.0 - self.rwp(net_counts, raw_counts, calc_profile)


DEFAULT_UVW = (0.008, -0.004, 0.010)
_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def caglioti_sigma(twotheta_deg, u, v, w, min_fwhm_deg=0.004):
    """Gaussian sigma (deg) from the Caglioti law FWHM^2 = U tan^2 + V tan + W.

    The floor only guards against a fitted polynomial dipping to zero or
    negative width; it must stay below real instrument widths, and synchrotron
    lines run as sharp as ~0.005 deg (lab Cu instruments sit near 0.05-0.1).
    """
    t = np.tan(np.radians(np.asarray(twotheta_deg, dtype=float) / 2.0))
    fwhm2 = u * t * t + v * t + w
    return np.sqrt(np.clip(fwhm2, min_fwhm_deg ** 2, None)) * _FWHM_TO_SIGMA


def synth_profile(stick_twotheta, stick_intensity, grid, uvw=None, sigma=0.15):
    """Smear a stick pattern onto a 2-theta grid, per-peak Caglioti width if uvw given.

    Unlike the legacy smearing this does not normalize: ProfileScorer refines the
    scale analytically, so absolute units are irrelevant but relative ones matter.
    """
    tt = np.asarray(stick_twotheta, dtype=float)
    intensity = np.asarray(stick_intensity, dtype=float)
    grid = np.asarray(grid, dtype=float)
    if len(tt) == 0:
        return np.zeros_like(grid)
    sig = caglioti_sigma(tt, *uvw)[:, None] if uvw is not None else float(sigma)
    return intensity @ np.exp(-0.5 * ((grid[None, :] - tt[:, None]) / sig) ** 2)


def ka2_sticks(twotheta, intensity, lam1=CU_KA1, lam2=CU_KA2, ratio=KA2_RATIO):
    """Append the K-alpha-2 companion of every K-alpha-1 stick (Bragg transform)."""
    tt = np.asarray(twotheta, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    sin2 = np.sin(np.radians(tt / 2.0)) * (lam2 / lam1)
    ok = sin2 < 1.0
    tt2 = 2.0 * np.degrees(np.arcsin(sin2[ok]))
    out_tt = np.concatenate([tt, tt2])
    out_int = np.concatenate([intensity, ratio * intensity[ok]])
    order = np.argsort(out_tt)
    return out_tt[order], out_int[order]


def merge_sticks(twotheta, intensity, min_sep_deg):
    """Collapse sticks closer than the experimental resolution into single
    intensity-weighted centroid sticks.

    The experiment's peak extraction merges anything closer than its minimum
    separation (unresolved low-angle Ka1/Ka2 pairs, overlapping reflections);
    the theoretical list must mirror that, or the unresolved companions sit in
    the score denominator as permanently unmatchable intensity.
    """
    tt = np.asarray(twotheta, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    if len(tt) < 2:
        return tt, intensity
    order = np.argsort(tt)
    tt, intensity = tt[order], intensity[order]
    out_tt, out_int = [], []
    group_tt, group_int = [tt[0]], [intensity[0]]
    for t, i in zip(tt[1:], intensity[1:]):
        if t - group_tt[-1] < min_sep_deg:
            group_tt.append(t)
            group_int.append(i)
        else:
            weight = np.array(group_int)
            out_tt.append(float(np.average(group_tt, weights=np.maximum(weight, 1e-12))))
            out_int.append(float(weight.sum()))
            group_tt, group_int = [t], [i]
    weight = np.array(group_int)
    out_tt.append(float(np.average(group_tt, weights=np.maximum(weight, 1e-12))))
    out_int.append(float(weight.sum()))
    return np.array(out_tt), np.array(out_int)


def theoretical_sticks(structure, calculator, two_theta_range, ka2=True, merge_below=None):
    """Discrete diffraction sticks for a structure; calculator must use CU_KA1
    when ka2 is on, so the doublet lands where the experiment has it.
    merge_below collapses sticks the experiment could not resolve as separate
    peaks (pass the experimental minimum peak separation in degrees)."""
    lo, hi = two_theta_range
    pattern = calculator.get_pattern(structure, two_theta_range=(lo, hi))
    tt = np.asarray(pattern.x, dtype=float)
    intensity = np.asarray(pattern.y, dtype=float)
    if ka2:
        tt, intensity = ka2_sticks(tt, intensity)
        keep = (tt >= lo) & (tt <= hi)
        tt, intensity = tt[keep], intensity[keep]
    if merge_below is not None:
        tt, intensity = merge_sticks(tt, intensity, merge_below)
    return tt, intensity


def fit_caglioti(grid_twotheta, net_counts, peak_twotheta, top_n=10,
                 window_deg=0.5, min_peaks=4):
    """Fit U, V, W from measured peak widths; falls back to DEFAULT_UVW.

    Width is taken as twice the LEFT half-width at half maximum: the K-alpha-2
    satellite always sits on the right flank of its K-alpha-1 line, so the left
    flank is the clean one.
    """
    grid = np.asarray(grid_twotheta, dtype=float)
    net = np.asarray(net_counts, dtype=float)
    order = np.argsort(net[np.searchsorted(grid, peak_twotheta).clip(0, len(grid) - 1)])[::-1]
    tans, fwhm2s = [], []
    used_summits = []
    for idx in order[:top_n * 2]:
        center = float(np.asarray(peak_twotheta)[idx])
        mask = np.abs(grid - center) <= window_deg
        if mask.sum() < 8:
            continue
        seg_tt, seg = grid[mask], net[mask]
        peak_pos = seg_tt[np.argmax(seg)]
        # a resolved Ka2 satellite's window argmaxes to its Ka1 summit; measuring
        # the same summit twice would double-weight that line in the fit
        if any(abs(peak_pos - p) < 1e-6 for p in used_summits):
            continue
        used_summits.append(peak_pos)
        baseline = seg.min()
        half = baseline + 0.5 * (seg.max() - baseline)
        left = seg_tt <= peak_pos
        below = np.where(seg[left] < half)[0]
        if len(below) == 0:
            continue
        i = below[-1]
        lt, lv = seg_tt[left], seg[left]
        if i + 1 >= len(lt):
            continue
        # linear interpolation of the half-max crossing on the left flank
        frac = (half - lv[i]) / max(lv[i + 1] - lv[i], 1e-12)
        crossing = lt[i] + frac * (lt[i + 1] - lt[i])
        hwhm = peak_pos - crossing
        if hwhm <= 0:
            continue
        tans.append(np.tan(np.radians(peak_pos / 2.0)))
        fwhm2s.append((2.0 * hwhm) ** 2)
        if len(tans) >= top_n:
            break

    if len(tans) < min_peaks:
        return DEFAULT_UVW, 0
    t = np.asarray(tans)
    design = np.column_stack([t * t, t, np.ones_like(t)])
    (u, v, w), *_ = np.linalg.lstsq(design, np.asarray(fwhm2s), rcond=None)
    check = u * t * t + v * t + w
    if not np.all(np.isfinite([u, v, w])) or np.any(check <= 0):
        return DEFAULT_UVW, 0
    return (float(u), float(v), float(w)), len(tans)


def load_reference(path, tt_max=None):
    """Load a two-column (2-theta, counts) reference, sorted, optionally truncated."""
    data = np.loadtxt(path)
    data = data[np.argsort(data[:, 0])]
    if tt_max is not None:
        data = data[data[:, 0] <= tt_max]
    return data[:, 0], data[:, 1]


def rolling_background(counts, step_deg, window_deg=2.0, percentile=10, smooth_deg=0.3):
    """Angle-dependent background estimate: rolling low percentile, then smoothed.

    The measured CuSiSe background is not a constant: it decays fast below 20 deg,
    humps mid-range and rises again near 100 deg, so a global scalar percentile
    leaves a structured pedestal behind.
    """
    size = max(3, int(round(window_deg / step_deg)))
    if size % 2 == 0:
        size += 1
    bg = percentile_filter(np.asarray(counts, dtype=float), percentile, size=size,
                           mode="nearest")
    return gaussian_filter1d(bg, max(1.0, smooth_deg / step_deg))


def extract_exp_sticks(twotheta, net_counts, min_dist_deg=0.10, prominence_frac=0.02,
                       height_frac=0.01):
    """Peak positions and heights from a background-subtracted experimental scan.

    Thresholds are physical: separation in degrees (converted using the actual
    grid step, unlike find_peaks' sample-count semantics) and prominence/height
    as fractions of the strongest net peak.
    """
    tt = np.asarray(twotheta, dtype=float)
    net = np.asarray(net_counts, dtype=float)
    top = net.max()
    if top <= 0 or len(tt) < 3:
        return np.array([]), np.array([])
    step = float(np.median(np.diff(tt)))
    idx, _ = find_peaks(net, height=height_frac * top, prominence=prominence_frac * top,
                        distance=max(1, int(round(min_dist_deg / step))))
    return tt[idx], net[idx]


def refine_scale(peak_scorer, exp_prep, theo_twotheta, theo_intensity,
                 bounds=(0.95, 1.05), n_grid=101):
    """Best isotropic lattice scale s (d -> s*d): coarse grid scan, local refine.

    Scanning happens on the stick score, where scaling is the multiplication
    Q -> Q/s — microseconds per point — and the bounded local minimizer only
    runs inside the winning bracket, where the smooth kernel objective is
    actually unimodal (the precondition the legacy optimize_lattice_scale
    silently violated on its multimodal piecewise-constant objective).
    Returns (s, score_at_s).
    """
    qt = q_of_twotheta(theo_twotheta, peak_scorer.wavelength)
    it = np.asarray(theo_intensity, dtype=float)
    grid = np.linspace(bounds[0], bounds[1], n_grid)
    scores = np.array([peak_scorer.score_prepared(exp_prep, qt / s, it) for s in grid])
    i0 = int(np.argmax(scores))
    if scores[i0] <= 0.0:
        # nothing overlaps anywhere in the bracket (wrong phase/wavelength):
        # an argmax over zeros would silently return the bracket edge
        return 1.0, 0.0
    ds = grid[1] - grid[0]
    lo, hi = max(bounds[0], grid[i0] - 2 * ds), min(bounds[1], grid[i0] + 2 * ds)
    result = minimize_scalar(lambda s: -peak_scorer.score_prepared(exp_prep, qt / s, it),
                             bounds=(lo, hi), method="bounded", options={"xatol": 1e-5})
    if -result.fun >= scores[i0]:
        return float(result.x), float(-result.fun)
    return float(grid[i0]), float(scores[i0])


def m20(exp_twotheta, calc_twotheta, wavelength, n_lines=20):
    """de Wolff figure of merit: does this lattice index the observed lines at all?

    A one-time pre-launch diagnostic (constant across a shared-lattice screen,
    so never part of the per-candidate score). Values above ~10 mean the
    reference pattern is indexed by the candidate lattice; low values catch
    wrong-wavelength / wrong-phase mistakes before hours are spent.
    Pass K-alpha-1-only calculated sticks.
    """
    def q_inv_d2(tt):
        d = wavelength / (2.0 * np.sin(np.radians(np.asarray(tt, dtype=float) / 2.0)))
        return 1.0 / d ** 2

    q_obs = np.sort(q_inv_d2(exp_twotheta))
    q_cal = np.sort(q_inv_d2(calc_twotheta))
    if len(q_obs) < 3 or len(q_cal) == 0:
        return float("nan")
    n = min(n_lines, len(q_obs))
    q_obs = q_obs[:n]
    q_last = q_obs[-1]
    eps = float(np.mean(np.min(np.abs(q_obs[:, None] - q_cal[None, :]), axis=1)))
    n_calc = int(np.sum(q_cal <= q_last * 1.001))
    if n_calc == 0:
        return 0.0
    return float(q_last / (2.0 * max(eps, 1e-12) * n_calc))
