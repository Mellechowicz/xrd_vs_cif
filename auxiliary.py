class AnalysisTools:
    @staticmethod
    def extract_volume_evolution(vasprun_data: dict) -> list:
        """Returns a list of cell volumes across ionic steps."""
        volumes = []
        for step in vasprun_data["steps"]:
            struct = step["structure"]
            volumes.append(struct.volume)
        return volumes

    @staticmethod
    def custom_external_constraint(structure) -> float:
        """Example external constraint function for the Penalty function."""
        # E.g., penalty if the volume expands beyond a certain threshold
        target_volume = 50.0
        return abs(structure.volume - target_volume) * 0.5

