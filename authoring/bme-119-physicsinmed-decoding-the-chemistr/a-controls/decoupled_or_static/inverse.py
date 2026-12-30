class UnitCell:
    def reconstruct(self,record):
        # Assume exact setpoint delivery. Integrate the correct variable-rate chemistry.
        return record['nominal'].copy()
