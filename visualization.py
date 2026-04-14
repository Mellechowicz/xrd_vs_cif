import matplotlib.pyplot as plt
import numpy as np

class XRDColorScheme:
    """Unified color definitions for XRD visualizations."""
    REFERENCE = '#00693c'   # Dartmouth Green
    CALCULATED = '#a71930'  # Madder Lake
    INDIVIDUAL = '#1e1e1e'  # Dark Gray/Black for individual intensity runs
    PEAK_REF = '#004d2c'    # Darker Green
    PEAK_SIM = '#7a1223'    # Darker Red
    MEDIAN = '#1e1e1e'      # Consistent neutral for median
    Q1 = '#4d9677'          # Lighter Green tint
    Q3 = '#c15e6e'          # Lighter Red tint

class Visualizer:
    @staticmethod
    def _handle_save(save_path=None):
        """Helper to reduce boilerplate for saving/showing plots."""
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    @staticmethod
    def plot_energy_convergence(vasprun_data: list, save_path: str = None):
        plt.figure(figsize=(8, 5))
        for run in vasprun_data:
            energies = [step["energy"] for step in run["steps"]]
            plt.plot(energies, marker='o', label=run["file"])
        plt.title("Energy Convergence per Ionic Step")
        plt.xlabel("Ionic Step")
        plt.ylabel("Energy (eV)")
        plt.legend()
        plt.grid(True)
        Visualizer._handle_save(save_path)

    @staticmethod
    def plot_dos(dos_obj, save_path: str = None):
        if not dos_obj:
            print("No DOS data available.")
            return
        plt.figure(figsize=(8, 5))
        energies = dos_obj.energies - dos_obj.efermi
        densities = dos_obj.densities[list(dos_obj.densities.keys())[0]]
        plt.plot(energies, densities)
        plt.axvline(x=0, color='r', linestyle='--', label="Fermi Level")
        plt.title("Total Density of States")
        plt.xlabel("Energy - E_f (eV)")
        plt.ylabel("Density of States")
        plt.xlim(-5, 5)
        plt.legend()
        Visualizer._handle_save(save_path)

    @staticmethod
    def plot_average_xrd(twotheta, avg_intensity, median=None, q1=None, q3=None, individual_intensities=None, reference_data=None, save_path=None):
        plt.figure(figsize=(10, 5))
        if individual_intensities is not None:
            for intensity in individual_intensities:
                plt.plot(twotheta, intensity, color=XRDColorScheme.INDIVIDUAL, alpha=0.15, linewidth=0.8)

        plt.plot(twotheta, avg_intensity, color=XRDColorScheme.CALCULATED, linewidth=2, label='Average Calculated')

        if reference_data is not None:
            ref_twotheta, ref_intensity = reference_data
            plt.plot(ref_twotheta, ref_intensity, color=XRDColorScheme.REFERENCE, linestyle='--', linewidth=1.5, alpha=0.8, label='Reference')

        if median is not None: plt.plot(twotheta, median, color=XRDColorScheme.MEDIAN, linestyle='-.', linewidth=1.5, label='Median')
        if q1 is not None and q3 is not None:
            plt.plot(twotheta, q1, color=XRDColorScheme.Q1, linestyle=':', label='1st Quartile (Q1)')
            plt.plot(twotheta, q3, color=XRDColorScheme.Q3, linestyle=':', label='3rd Quartile (Q3)')

        plt.xlabel(r"$2\theta$ (degrees)")
        plt.ylabel("Intensity (a.u.)")
        plt.title("Calculated XRD Pattern")
        plt.legend()
        plt.grid(axis='x', alpha=0.5)
        Visualizer._handle_save(save_path)

    @staticmethod
    def plot_xrd_comparison(spec_ref, spec_sim, results: dict, save_path: str = None, opt_vol_ratio: float = None):
        """Replaces XRDCompareVisualizer."""
        plt.figure(figsize=(12, 6))
        plt.plot(spec_ref.twotheta, spec_ref.intensity, label=f"{spec_ref.label} (Profile)", color=XRDColorScheme.REFERENCE, alpha=0.7)
        plt.plot(spec_sim.twotheta, spec_sim.intensity, label=f"{spec_sim.label} (Profile)", color=XRDColorScheme.CALCULATED, alpha=0.7, linestyle='--')
        plt.scatter(spec_ref.peaks_2theta, spec_ref.peaks_intensity, color=XRDColorScheme.PEAK_REF, marker='v', zorder=5)
        plt.scatter(spec_sim.peaks_2theta, spec_sim.peaks_intensity, color=XRDColorScheme.PEAK_SIM, marker='^', zorder=5)

        title = f"XRD Comparison\nOverall Match Probability: {results['overall_match_probability']:.2%}"
        if opt_vol_ratio is not None: title += f" (Opt. Vol Ratio: {opt_vol_ratio:.3f})"
        plt.title(title)
        plt.xlabel(r"$2\theta$ (degrees)")
        plt.ylabel("Relative Intensity (%)")

        textstr = f"Profile Sim: {results['profile_cosine_similarity']:.3f}\nPeak Score: {results['peak_matching_score']:.3f}"
        plt.gca().text(0.02, 0.95, textstr, transform=plt.gca().transAxes, fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.legend(loc='upper right')
        plt.grid(True, alpha=0.3)
        Visualizer._handle_save(save_path)

