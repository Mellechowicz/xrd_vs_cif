from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Poscar, Kpoints, Incar
from pymatgen.io.vasp.outputs import Vasprun

class StructureIO:
    @staticmethod
    def read_cif(filepath: str) -> Structure:
        struct = Structure.from_file(filepath)
        # Refined CIFs may list special-position coordinates with mixed precision (e.g.
        # y=0.1749, z=0.17495 on a 48h site), splitting one orbit into near-coincident
        # duplicates that inflate partial occupancies. Collapse them.
        struct.merge_sites(tol=0.05, mode="delete")
        return struct

    @staticmethod
    def write_cif(structure: Structure, filepath: str): structure.to(fmt="cif", filename=filepath)

    @staticmethod
    def read_poscar(filepath: str) -> Structure: return Poscar.from_file(filepath).structure

    @staticmethod
    def write_poscar(structure: Structure, filepath: str): Poscar(structure.get_sorted_structure()).write_file(filepath)

    @staticmethod
    def poscar_str(structure: Structure) -> str: return str(Poscar(structure.get_sorted_structure()))

class VasprunParser:
    def __init__(self, filepaths: list):
        self.filepaths = filepaths

    def parse(self):
        data = []
        for path in self.filepaths:
            vrun = Vasprun(path, parse_dos=True)
            run_data = {
                    "file": path, "final_energy": vrun.final_energy, "dos": vrun.tdos,
                    "magmoms": vrun.parameters.get("MAGMOM", None), "steps": []
                    }
            for step in vrun.ionic_steps:
                run_data["steps"].append({
                    "structure": step["structure"],
                    "energy": step["electronic_steps"][-1]["e_wo_entrp"],
                    "forces": step.get("forces", []), "stress": step.get("stress", [])
                    })
            data.append(run_data)
        return data

