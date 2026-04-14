from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Poscar, Kpoints, Incar
from pymatgen.io.vasp.outputs import Vasprun

class StructureIO:
    @staticmethod
    def read_cif(filepath: str) -> Structure: return Structure.from_file(filepath)

    @staticmethod
    def write_cif(structure: Structure, filepath: str): structure.to(fmt="cif", filename=filepath)

    @staticmethod
    def read_poscar(filepath: str) -> Structure: return Poscar.from_file(filepath).structure

    @staticmethod
    def write_poscar(structure: Structure, filepath: str): Poscar(structure.get_sorted_structure()).write_file(filepath)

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

