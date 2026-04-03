import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

class Visualizer:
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
        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()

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
        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()

    @staticmethod
    def plot_average_xrd(twotheta, avg_intensity, median=None, q1=None, q3=None, individual_intensities=None, reference_data=None, save_path=None):
        """Plots the averaged XRD pattern, median, Q1, Q3, overlaying individual runs and an optional reference."""
        plt.figure(figsize=(10, 5))

        if individual_intensities is not None:
            for intensity in individual_intensities:
                plt.plot(twotheta, intensity, color='gray', alpha=0.15, linewidth=0.8)

        plt.plot(twotheta, avg_intensity, color='blue', linewidth=2, label='Average Calculated')

        if reference_data is not None:
            ref_twotheta, ref_intensity = reference_data
            plt.plot(ref_twotheta, ref_intensity, color='red', linestyle='--', linewidth=1.5, alpha=0.8, label='Reference')

        if median is not None:
            plt.plot(twotheta, median, color='red', linestyle='-.', linewidth=1.5, label='Median')
        if q1 is not None and q3 is not None:
            plt.plot(twotheta, q1, color='green', linestyle=':', linewidth=1.2, label='1st Quartile (Q1)')
            plt.plot(twotheta, q3, color='purple', linestyle=':', linewidth=1.2, label='3rd Quartile (Q3)')

        plt.xlabel(r"$2\theta$ (degrees)")
        plt.ylabel("Intensity (a.u.)")
        plt.title("Calculated XRD Pattern")
        plt.legend()
        plt.grid(axis='x', alpha=0.5)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300)
            plt.close()
        else:
            plt.show()

    @staticmethod
    def plot_xrd_stats_with_std(twotheta, avg_intensity, std_intensity, save_path=None):
        """Plots the averaged XRD pattern where curve width and opacity depend on std deviation."""
        plt.figure(figsize=(10, 5))

        # 1. Map standard deviation to point sizes (acting as curve width)
        sizes = 2 + (std_intensity * 7)

        # 2. Map standard deviation to opacity (alpha)
        alphas = np.clip(1.0 / (1.0 + np.power(0.333335*std_intensity,6)), 0.01, 0.8)

        # Create an RGBA array for the scatter plot
        base_color = mcolors.to_rgb('blue')
        rgba_colors = np.zeros((len(twotheta), 4))
        rgba_colors[:, 0] = base_color[0]
        rgba_colors[:, 1] = base_color[1]
        rgba_colors[:, 2] = base_color[2]
        rgba_colors[:, 3] = alphas

        # Plot the variable-width, variable-opacity curve using scatter
        plt.scatter(
                twotheta, avg_intensity,
                s=sizes, c=rgba_colors, edgecolors='none', zorder=5,
                label='Average (width & opacity ~ std)'
                )

        # Faint baseline to guarantee continuity
        plt.plot(twotheta, avg_intensity, color='blue', linewidth=0.5, alpha=0.3, zorder=4)

        plt.xlabel(r"$2\theta$ (degrees)")
        plt.ylabel("Intensity (a.u.)")
        plt.title("Calculated XRD Pattern (Std Dev as Width)")
        plt.legend()
        plt.grid(axis='x', alpha=0.5)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300)
            plt.close()
        else:
            plt.show()

    @staticmethod
    def plot_sort_visualization(original_struct, sorted_struct, save_path=None):
        orig_elements = [site.species_string for site in original_struct]
        sorted_elements = [site.species_string for site in sorted_struct]

        # Preserve ordering to map consistent colors
        unique_elements = list(dict.fromkeys(orig_elements))
        cmap = plt.get_cmap('tab10')
        el_to_color = {el: cmap(i % 10) for i, el in enumerate(unique_elements)}

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 4))

        # Plot the Original Element Sequence
        for i, el in enumerate(orig_elements):
            ax1.axvspan(i, i+1, facecolor=el_to_color[el], edgecolor='none')
        ax1.set_xlim(0, len(orig_elements))
        ax1.set_title("Original POSCAR Sequence (Scattered)")
        ax1.set_yticks([])
        ax1.set_xticks([])

        # Plot the Sorted Element Sequence
        for i, el in enumerate(sorted_elements):
            ax2.axvspan(i, i+1, facecolor=el_to_color[el], edgecolor='none')
        ax2.set_xlim(0, len(sorted_elements))
        ax2.set_title("Sorted POSCAR Sequence (Grouped)")
        ax2.set_yticks([])
        ax2.set_xlabel("Atom Sequence Index (Line number in POSCAR)")

        # Create a unified legend
        handles = [plt.Rectangle((0, 0), 1, 1, color=el_to_color[el]) for el in unique_elements]
        fig.legend(handles, unique_elements, loc='center right', title="Elements")

        # Adjust layout to make room for legend
        plt.subplots_adjust(right=0.88, top=0.9, hspace=0.3)

        if save_path:
            plt.savefig(save_path, dpi=300)
            plt.close()
        else:
            plt.show()

