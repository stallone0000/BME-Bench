# Modified 2026-12-30. Gene-wide reconstruction hook.
from families import UMIFilter

class Filter(UMIFilter):
    def _construct_umi_dict(self, molecule_list):
        """Current gene and epoch only. Map each inferred (barcode, UMI) to its member assignments."""
        return {}
