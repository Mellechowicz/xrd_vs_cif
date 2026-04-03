import numpy as np
from scipy.signal import find_peaks
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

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
        """
        Returns a new XRDSpectrum by applying an isotropic lattice scale factor 's'.
        Volume scales by s^3.
        """
        theta_rad = np.radians(self.twotheta / 2.0)

        # Calculate new sin(theta). Clip to prevent domain errors for values slightly > 1.0.
        sin_theta_new = np.clip(np.sin(theta_rad) / s_factor, -1.0, 1.0)

        theta_new_rad = np.arcsin(sin_theta_new)
        twotheta_new = np.degrees(theta_new_rad) * 2.0

        new_label = self.label if self.is_scaled else f"{self.label} (Opt. Vol)"
        new_spec = XRDSpectrum(twotheta_new, self.intensity, label=new_label, is_scaled=True)

        # If peaks are already extracted, scale them too to save computation time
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
        aligned_intensity2 = interp_func(spec1.twotheta)
        return spec1.intensity, aligned_intensity2

    def profile_similarity(self, spec1: XRDSpectrum, spec2: XRDSpectrum) -> float:
        int1, int2 = self._interpolate_to_common_grid(spec1, spec2)
        if np.linalg.norm(int1) == 0 or np.linalg.norm(int2) == 0:
            return 0.0
        similarity = cosine_similarity(int1.reshape(1, -1), int2.reshape(1, -1))[0][0]
        return max(0.0, float(similarity))

    def peak_matching_score(self, spec1: XRDSpectrum, spec2: XRDSpectrum) -> float:
        if len(spec1.peaks_2theta) == 0 or len(spec2.peaks_2theta) == 0:
            return 0.0

        matches = 0
        intensity_penalties = 0.0

        for t1, i1 in zip(spec1.peaks_2theta, spec1.peaks_intensity):
            distances = np.abs(spec2.peaks_2theta - t1)
            min_idx = np.argmin(distances)

            if distances[min_idx] <= self.tolerance:
                matches += 1
                i2 = spec2.peaks_intensity[min_idx]
                intensity_penalties += np.abs(i1 - i2) / 100.0

        max_peaks = max(len(spec1.peaks_2theta), len(spec2.peaks_2theta))
        match_ratio = matches / max_peaks

        if matches > 0:
            avg_penalty = intensity_penalties / matches
            score = match_ratio * (1.0 - (avg_penalty * 0.5))
        else:
            score = 0.0

        return max(0.0, score)

    def assess_probability(self, spec1: XRDSpectrum, spec2: XRDSpectrum) -> dict:
        if len(spec1.peaks_2theta) == 0: spec1.extract_peaks()
        if len(spec2.peaks_2theta) == 0: spec2.extract_peaks()

        prof_sim = self.profile_similarity(spec1, spec2)
        peak_sim = self.peak_matching_score(spec1, spec2)
        overall_prob = (prof_sim * 0.6) + (peak_sim * 0.4)

        return {
                "profile_cosine_similarity": prof_sim,
                "peak_matching_score": peak_sim,
                "overall_match_probability": overall_prob
                }

    def optimize_lattice_scale(self, spec_ref: XRDSpectrum, spec_theo: XRDSpectrum, s_bounds=(0.95, 1.05), tol=1e-3):
        """
        Finds the optimal linear lattice scaling factor 's' to maximize similarity.
        s_bounds: Bounds for linear scale.
        tol: Optimization tolerance.
        """
        if len(spec_ref.peaks_2theta) == 0: spec_ref.extract_peaks()
        if len(spec_theo.peaks_2theta) == 0: spec_theo.extract_peaks()

        def objective(s):
            scaled_theo = spec_theo.scale_lattice(s)
            score = self.assess_probability(spec_ref, scaled_theo)['overall_match_probability']
            return -score

        # Pass the tol parameter here
        result = minimize_scalar(objective, bounds=s_bounds, method='bounded', options={'xatol': tol})
        best_s = result.x
        best_theo_spec = spec_theo.scale_lattice(best_s)
        best_results = self.assess_probability(spec_ref, best_theo_spec)

        return {
            "optimal_linear_scale": best_s,
            "optimal_volume_ratio": best_s ** 3,
            "optimized_spectrum": best_theo_spec,
            "metrics": best_results
        }

class XRDCompareVisualizer:
    @staticmethod
    def plot_comparison(spec_ref: XRDSpectrum, spec_sim: XRDSpectrum, results: dict, save_path: str = None, opt_vol_ratio: float = None):
        plt.figure(figsize=(12, 6))

        plt.plot(spec_ref.twotheta, spec_ref.intensity, label=f"{spec_ref.label} (Profile)", color='blue', alpha=0.7)
        plt.plot(spec_sim.twotheta, spec_sim.intensity, label=f"{spec_sim.label} (Profile)", color='red', alpha=0.7, linestyle='--')

        plt.scatter(spec_ref.peaks_2theta, spec_ref.peaks_intensity, color='darkblue', marker='v', zorder=5)
        plt.scatter(spec_sim.peaks_2theta, spec_sim.peaks_intensity, color='darkred', marker='^', zorder=5)

        title = f"XRD Comparison\nOverall Match Probability: {results['overall_match_probability']:.2%}"
        if opt_vol_ratio is not None:
            title += f" (Opt. Vol Ratio: {opt_vol_ratio:.3f})"

        plt.title(title)
        plt.xlabel(r"$2\theta$ (degrees)")
        plt.ylabel("Relative Intensity (%)")
        plt.xlim(min(spec_ref.twotheta.min(), spec_sim.twotheta.min()), max(spec_ref.twotheta.max(), spec_sim.twotheta.max()))

        textstr = '\n'.join((
            f"Profile Sim: {results['profile_cosine_similarity']:.3f}",
            f"Peak Score: {results['peak_matching_score']:.3f}"
            ))
        plt.gca().text(0.02, 0.95, textstr, transform=plt.gca().transAxes, fontsize=10,
                       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.legend(loc='upper right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300)
            plt.close()
        else:
            plt.show()

