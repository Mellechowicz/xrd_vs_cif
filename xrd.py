import numpy as np
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from scipy.signal import find_peaks
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar
from sklearn.metrics.pairwise import cosine_similarity

class XRDAnalyzer:
    def __init__(self, wavelength: float = 1.54059):
        self.calculator = XRDCalculator(wavelength=wavelength)

    def get_discrete_pattern(self, structure):
        return self.calculator.get_pattern(structure)

    def get_smeared_profile(self, structure, two_theta_range=(0, 90), step=0.05, sigma=0.15):
        pattern = self.calculator.get_pattern(structure, two_theta_range=two_theta_range)
        twotheta_grid = np.arange(two_theta_range[0], two_theta_range[1], step)
        intensity_grid = np.zeros_like(twotheta_grid)

        if len(pattern.x) > 0:
            peaks = np.asarray(pattern.x)[:, None]
            intensity_grid = np.asarray(pattern.y) @ np.exp(-0.5 * ((twotheta_grid[None, :] - peaks) / sigma) ** 2)

        max_int = np.max(intensity_grid)
        if max_int > 0:
            intensity_grid = 100 * intensity_grid / max_int

        return twotheta_grid, intensity_grid

class XRDSpectrum:
    def __init__(self, twotheta: np.ndarray, intensity: np.ndarray, label: str = "Spectrum", is_scaled=False):
        self.twotheta = np.array(twotheta)
        self.intensity = (np.array(intensity) / np.max(intensity)) * 100 if np.max(intensity) > 0 else np.array(intensity)
        self.label = label
        self.is_scaled = is_scaled
        self.peaks_2theta = np.array([])
        self.peaks_intensity = np.array([])

    def extract_peaks(self, height=1.0, distance=5, prominence=2.0):
        peak_indices, _ = find_peaks(self.intensity, height=height, distance=distance, prominence=prominence)
        self.peaks_2theta = self.twotheta[peak_indices]
        self.peaks_intensity = self.intensity[peak_indices]
        return self.peaks_2theta, self.peaks_intensity

    def scale_lattice(self, s_factor: float):
        theta_rad = np.radians(self.twotheta / 2.0)
        sin_theta_new = np.clip(np.sin(theta_rad) / s_factor, -1.0, 1.0)
        twotheta_new = np.degrees(np.arcsin(sin_theta_new)) * 2.0

        new_label = self.label if self.is_scaled else f"{self.label} (Opt. Vol)"
        new_spec = XRDSpectrum(twotheta_new, self.intensity, label=new_label, is_scaled=True)

        if len(self.peaks_2theta) > 0:
            peak_theta_rad = np.radians(self.peaks_2theta / 2.0)
            peak_sin_new = np.clip(np.sin(peak_theta_rad) / s_factor, -1.0, 1.0)
            new_spec.peaks_2theta = np.degrees(np.arcsin(peak_sin_new)) * 2.0
            new_spec.peaks_intensity = np.copy(self.peaks_intensity)

        return new_spec

class XRDComparator:
    def __init__(self, tolerance_2theta: float = 0.5):
        self.tolerance = tolerance_2theta

    def _interpolate_to_common_grid(self, spec1: XRDSpectrum, spec2: XRDSpectrum):
        interp_func = interp1d(spec2.twotheta, spec2.intensity, bounds_error=False, fill_value=0.0)
        return spec1.intensity, interp_func(spec1.twotheta)

    def profile_similarity(self, spec1: XRDSpectrum, spec2: XRDSpectrum) -> float:
        int1, int2 = self._interpolate_to_common_grid(spec1, spec2)
        if np.linalg.norm(int1) == 0 or np.linalg.norm(int2) == 0: return 0.0
        return max(0.0, float(cosine_similarity(int1.reshape(1, -1), int2.reshape(1, -1))[0][0]))

    def peak_matching_score(self, spec1: XRDSpectrum, spec2: XRDSpectrum) -> float:
        if len(spec1.peaks_2theta) == 0 or len(spec2.peaks_2theta) == 0: return 0.0
        matches, intensity_penalties = 0, 0.0

        for t1, i1 in zip(spec1.peaks_2theta, spec1.peaks_intensity):
            distances = np.abs(spec2.peaks_2theta - t1)
            min_idx = np.argmin(distances)
            if distances[min_idx] <= self.tolerance:
                matches += 1
                intensity_penalties += np.abs(i1 - spec2.peaks_intensity[min_idx]) / 100.0

        max_peaks = max(len(spec1.peaks_2theta), len(spec2.peaks_2theta))
        if matches == 0: return 0.0
        return max(0.0, (matches / max_peaks) * (1.0 - ((intensity_penalties / matches) * 0.5)))

    def assess_probability(self, spec1: XRDSpectrum, spec2: XRDSpectrum) -> dict:
        if len(spec1.peaks_2theta) == 0: spec1.extract_peaks()
        if len(spec2.peaks_2theta) == 0: spec2.extract_peaks()

        prof_sim = self.profile_similarity(spec1, spec2)
        peak_sim = self.peak_matching_score(spec1, spec2)
        return {
                "profile_cosine_similarity": prof_sim,
                "peak_matching_score": peak_sim,
                "overall_match_probability": (prof_sim * 0.6) + (peak_sim * 0.4)
                }

    def optimize_lattice_scale(self, spec_ref: XRDSpectrum, spec_theo: XRDSpectrum, s_bounds=(0.95, 1.05), tol=1e-3):
        if len(spec_ref.peaks_2theta) == 0: spec_ref.extract_peaks()
        if len(spec_theo.peaks_2theta) == 0: spec_theo.extract_peaks()

        def objective(s):
            scaled_theo = spec_theo.scale_lattice(s)
            return -self.assess_probability(spec_ref, scaled_theo)['overall_match_probability']

        result = minimize_scalar(objective, bounds=s_bounds, method='bounded', options={'xatol': tol})
        best_theo_spec = spec_theo.scale_lattice(result.x)

        return {
                "optimal_linear_scale": result.x,
                "optimal_volume_ratio": result.x ** 3,
                "optimized_spectrum": best_theo_spec,
                "metrics": self.assess_probability(spec_ref, best_theo_spec)
                }

