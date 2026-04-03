# This module provides functions for reading and writing CIF files, as well as parsing VASP input and output files.

# CIF file handling
from pymatgen.core import Structure

class CifIO:
    @staticmethod
    def read_cif(filepath: str) -> Structure:
        """Reads a CIF file and returns a pymatgen Structure object."""
        return Structure.from_file(filepath)

    @staticmethod
    def write_cif(structure: Structure, filepath: str):
        """Writes a pymatgen Structure object to a CIF file."""
        structure.to(fmt="cif", filename=filepath)

# VASP input parsing and writing
from pymatgen.io.vasp.inputs import Poscar, Kpoints, Incar

class VaspIO:
    @staticmethod
    def read_poscar(filepath: str) -> Structure:
        return Poscar.from_file(filepath).structure

    @staticmethod
    def write_poscar(structure: Structure, filepath: str):
        Poscar(structure).write_file(filepath)

    @staticmethod
    def write_default_incar(filepath: str, extra_params: dict = None):
        """Writes an INCAR with typical default parameters for a standard relaxation."""
        params = {
                "ENCUT": 520,
                "ISMEAR": 0,
                "SIGMA": 0.05,
                "IBRION": 2,
                "ISIF": 3,
                "NSW": 100,
                "EDIFF": 1e-5,
                "EDIFFG": -0.01,
                "ALGO": "Fast",
                "LREAL": "Auto"
                }
        if extra_params:
            params.update(extra_params)
        Incar(params).write_file(filepath)

    @staticmethod
    def write_kpoints(filepath: str, grid: list = [4, 4, 4]):
        """Writes a standard Gamma-centered KPOINTS file."""
        Kpoints.gamma_automatic(kpts=grid).write_file(filepath)

# VASP output parsing
from pymatgen.io.vasp.outputs import Vasprun

class VasprunParser:
    def __init__(self, filepaths: list):
        self.filepaths = filepaths
        self.data = []

    def parse(self):
        for path in self.filepaths:
            vrun = Vasprun(path, parse_dos=True)
            run_data = {
                    "file": path,
                    "final_energy": vrun.final_energy,
                    "dos": vrun.tdos,
                    "steps": []
                    }

            # Extract data per ionic step
            for step in vrun.ionic_steps:
                step_info = {
                        "structure": step["structure"],
                        "energy": step["electronic_steps"][-1]["e_wo_entrp"],
                        "forces": step.get("forces", []),
                        "stress": step.get("stress", [])
                        }
                run_data["steps"].append(step_info)

            # Magmoms are usually extracted at the end of the run if ISPIN=2
            try:
                run_data["magmoms"] = vrun.parameters.get("MAGMOM", [])
            except Exception:
                run_data["magmoms"] = None

            self.data.append(run_data)
        return self.data

