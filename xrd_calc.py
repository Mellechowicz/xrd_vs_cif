import numpy as np
from pymatgen.analysis.diffraction.xrd import XRDCalculator

class XRDAnalyzer:
    def __init__(self, wavelength: float = 1.54059):
        # We pass the float wavelength directly to pymatgen's XRDCalculator
        self.calculator = XRDCalculator(wavelength=wavelength)

    def get_discrete_pattern(self, structure):
        """Returns the raw, discrete pymatgen XRDPattern object."""
        return self.calculator.get_pattern(structure)

    def get_smeared_profile(self, structure, two_theta_range=(0, 90), step=0.05, sigma=0.15):
        """
        Converts discrete XRD peaks into a continuous smeared profile using
        Gaussian broadening. This allows averaging across multiple structures.
        """
        # Ensure we pass two_theta_range to pymatgen so it doesn't compute beyond it
        pattern = self.calculator.get_pattern(structure, two_theta_range=two_theta_range)

        twotheta_grid = np.arange(two_theta_range[0], two_theta_range[1], step)
        intensity_grid = np.zeros_like(twotheta_grid)

        for two_theta, intensity in zip(pattern.x, pattern.y):
            intensity_grid += intensity * np.exp(-0.5 * ((twotheta_grid - two_theta) / sigma) ** 2)

        max_int = np.max(intensity_grid)
        if max_int > 0:
            intensity_grid = 100 * intensity_grid / max_int

        return twotheta_grid, intensity_grid

    def get_pattern(self, structure):
        return self.calculator.get_pattern(structure)

