"""Scoring v2: physically grounded XRD similarity for candidate screening.

Replaces the legacy binary-window peak matching (xrd.XRDComparator) with a
one-to-one assignment of discrete diffraction sticks in Q-space, where a
relative lattice error produces a constant relative shift instead of the
tan(theta)-growing 2-theta shift a fixed angular window cannot represent.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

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
