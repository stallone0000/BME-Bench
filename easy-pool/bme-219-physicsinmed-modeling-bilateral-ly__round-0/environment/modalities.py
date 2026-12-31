from typing import Literal, TypeVar

import numpy as np


class Modality:
    """Stores the confusion matrix of a diagnostic modality."""

    def __init__(
        self,
        spec: float,
        sens: float,
        is_trinary: bool = False,
    ) -> None:
        """Initialize the modality."""
        if not (0.0 <= sens <= 1.0 and 0.0 <= spec <= 1.0):
            raise ValueError("Senstivity and specificity must be between 0 and 1.")

        self.spec = spec
        self.sens = sens
        self.is_trinary = is_trinary

    def __hash__(self) -> int:
        """Return a hash of the modality.

        This is computed from the confusion matrix of the modality.
        """
        return hash(self.confusion_matrix.tobytes())

    def __eq__(self, other: object) -> bool:
        """Check if two modalities are equal."""
        if not isinstance(other, Modality):
            return False

        return np.all(self.confusion_matrix == other.confusion_matrix)

    def __repr__(self) -> str:
        """Return a string representation of the modality."""
        return (
            f"{type(self).__name__}("
            f"spec={self.spec!r}, "
            f"sens={self.sens!r}, "
            f"is_trinary={self.is_trinary!r})"
        )

    @property
    def spec(self) -> float:
        """Return the specificity of the modality."""
        return self._spec

    @spec.setter
    def spec(self, value: float) -> None:
        """Set the specificity of the modality."""
        if not 0.0 <= value <= 1.0:
            raise ValueError("Specificity must be between 0 and 1.")

        if hasattr(self, "_confusion_matrix"):
            del self._confusion_matrix

        self._spec = value

    @property
    def sens(self) -> float:
        """Return the sensitivity of the modality."""
        return self._sens

    @sens.setter
    def sens(self, value: float) -> None:
        """Set the sensitivity of the modality."""
        if not 0.0 <= value <= 1.0:
            raise ValueError("Sensitivity must be between 0 and 1.")

        if hasattr(self, "_confusion_matrix"):
            del self._confusion_matrix

        self._sens = value

    def compute_confusion_matrix(self) -> np.ndarray:
        """Compute the confusion matrix of the modality."""
        return np.array(
            [
                [self.spec, 1.0 - self.spec],
                [1.0 - self.sens, self.sens],
            ],
        )

    @property
    def confusion_matrix(self) -> np.ndarray:
        """Return the confusion matrix of the modality."""
        if not hasattr(self, "_confusion_matrix"):
            self.confusion_matrix = self.compute_confusion_matrix()

        if self.is_trinary and not self._confusion_matrix.shape[0] == 3:
            self.confusion_matrix = self.compute_confusion_matrix()

        return self._confusion_matrix

    @confusion_matrix.setter
    def confusion_matrix(self, value: np.ndarray) -> None:
        """Set the confusion matrix of the modality."""
        self.check_confusion_matrix(value)
        self._confusion_matrix = value

    def check_confusion_matrix(self, value: np.ndarray) -> None:
        """Check if the confusion matrix is valid."""
        row_sums = np.sum(value, axis=1)
        if not np.allclose(row_sums, 1.0):
            raise ValueError("Rows of confusion matrix must sum to one.")

        if not np.all(np.greater_equal(value, 0.0)):
            raise ValueError("Confusion matrix must be non-negative.")

        if not np.all(np.less_equal(value, 1.0)):
            raise ValueError("Confusion matrix must be less than or equal to one.")

        if self.is_trinary and value.shape[0] != 3:
            raise ValueError("Confusion matrix must have 3 rows for trinary models.")

        if not self.is_trinary and value.shape[0] != 2:
            raise ValueError("Confusion matrix must have 2 rows for binary models.")
