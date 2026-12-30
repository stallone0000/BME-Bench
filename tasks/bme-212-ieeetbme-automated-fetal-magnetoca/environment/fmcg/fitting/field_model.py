import numpy as np
import torch
import logging

class ForwardModel:
    """
    FieldModel implements a magnetic field model using magnetic dipoles and computes
    the resulting fields at given sensor locations using various methods (temporal, linear).

    Attributes:
        r_sensors (torch.Tensor or array-like): Coordinates of the sensors.
        device (str): The computing device (e.g., "cpu", "cuda").
        r_scaling (torch.Tensor): Scaling factor for dipole positions.
        m_scaling (torch.Tensor): Scaling factor for dipole moments.
        axis_mask (torch.Tensor): A mask applied to the sensor axes for plotting (expected shape: (16, 3)).

    """

    def __init__(
        self, r_sensors, r_scaling=1, m_scaling=1, device="cpu", axis_mask=None
    ):
        if not isinstance(r_sensors, torch.Tensor):
            r_sensors = torch.tensor(r_sensors, dtype=torch.float32, device=device)
        self.r_sensors = r_sensors
        self.dof_per_dipole = 6
        self.device = device
        if not isinstance(r_scaling, torch.Tensor):
            r_scaling = torch.tensor(r_scaling, dtype=torch.float32, device=device)
        if not isinstance(m_scaling, torch.Tensor):
            m_scaling = torch.tensor(m_scaling, dtype=torch.float32, device=device)
        if r_scaling.ndim == 1:
            r_scaling = r_scaling.unsqueeze(-1)
        if m_scaling.ndim == 1:
            m_scaling = m_scaling.unsqueeze(-1)

        self.r_scaling = r_scaling
        self.m_scaling = m_scaling

        if axis_mask is None:
            axis_mask = torch.ones((16, 3), dtype=torch.float32, device=device)
        if not isinstance(axis_mask, torch.Tensor):
            axis_mask = torch.tensor(axis_mask, dtype=torch.float32, device=device)
        # axis_mask[axis_mask == 0] = float('nan')
        self.axis_mask = axis_mask
        assert axis_mask.shape == (16, 3)

    def forward_linear(self, r_dipoles, m_dipoles=None, as_numpy=False, silent=False):
        """
        Compute the linear magnetic field operator determined by the displacement vectors r_dipoles. If corresponding
        magnetic moments m_dipoles are provided, the magnetic field is returned, obtained by multiplying the operator
        with the magnetic moments. The field is returned in uT.

        **Note:** This produces the same results as `forward_temporal` when `m_dipoles` and `r_dipoles` are provided.
        However, unlike `forward_temporal`, which computes the result in a compact form to potentially reduce memory usage,
        this implementation constructs the linear operator explicitly.


        Parameters
        -----------
        r_dipoles : array-like or torch.Tensor
            Positions of the dipoles. Should be of shape (D, 3) or (T, D, 3), where D is the number of dipoles
            and T is the number of time steps. If not a torch.Tensor, it will be converted to one.
        m_dipoles : array-like or torch.Tensor, optional
            Magnetic moments of the dipoles. Should be of shape (D, 3) or (T, D, 3). If not provided, the function
            will return the magnetic field operator matrix. If not a torch.Tensor, it will be converted to one.
        as_numpy : bool, optional
            If True, the output will be converted to a NumPy array. Default is False.

        Returns:
        --------
        torch.Tensor
            If `m_dipoles` is provided, returns the magnetic field tensor of shape (T, S, 3), where S is the number
            of sensors. If `m_dipoles` is not provided, returns the magnetic field operator matrix of shape (T, S*3, D*3).
        """
        if not isinstance(r_dipoles, torch.Tensor) and not silent:
            r_dipoles = torch.tensor(
                r_dipoles.copy(), dtype=torch.float32, device=self.device
            )
            logging.debug(
                "Warning: not a tensor. Continuing without tracking gradients."
            )

        assert r_dipoles.shape[-1] == 3

        if r_dipoles.ndim == 1:
            r_dipoles = r_dipoles.reshape((1, 3))
        if r_dipoles.ndim == 2:
            r_dipoles = r_dipoles.reshape((1, -1, 3))

        if m_dipoles is not None:
            if not isinstance(m_dipoles, torch.Tensor) and not silent:
                m_dipoles = torch.tensor(
                    m_dipoles.copy(), dtype=torch.float32, device=self.device
                )
                logging.debug(
                    "Warning: not a tensor. Continuing without tracking gradients."
                )

            assert m_dipoles.shape[-1] == 3

            if m_dipoles.ndim == 1:
                m_dipoles = m_dipoles.reshape((1, 3))
            if m_dipoles.ndim == 2:
                m_dipoles = m_dipoles.reshape((1, -1, 3))

            assert m_dipoles.ndim == 3 and r_dipoles.ndim == 3
            assert m_dipoles.shape[-2] == r_dipoles.shape[-2]

            T, D, _ = m_dipoles.shape  # [T x D x 3]
            m_vec = m_dipoles.reshape(T, D * 3, 1)  # [T x D*3 x 1]

        # Compute displacement vectors and norms
        r = self.r_sensors.reshape(1, -1, 1, 3) - r_dipoles.reshape(
            r_dipoles.shape[0], 1, -1, 3
        )  # [T x S x D x 3]
        r_norm = torch.norm(r, dim=-1, keepdim=True)  # [T x S x D x 1]
        r_hat = r / r_norm  # unit vector, same shape as r

        # Compute linear magnetic field operator
        mu0_4pi = 0.1  # mu0 / (4 * pi);  in uT | mu0 = 4pi * 10^-7 H/m
        r_outer = r_hat.unsqueeze(-1) * r_hat.unsqueeze(-2)  # [T x S x D x 3 x 3]
        I = torch.eye(3, device=r.device).view(1, 1, 1, 3, 3)  # [1 x 1 x 1 x 3 x 3]
        A = (
            mu0_4pi * (3 * r_outer - I) / (r_norm**3).unsqueeze(-1)
        )  # [T x S x D x 3 x 3]

        # Compute magnetic field linear by reshaping into vectorized representation
        T, S, D, _, _ = A.shape
        A_mat = A.permute(0, 1, 3, 2, 4).reshape(T, S * 3, D * 3)  # [T x S*3 x D*3]

        if m_dipoles is None:
            if self.axis_mask is not None:
                A_mat = A_mat[:, self.axis_mask.flatten() == 1]

            if as_numpy:
                A_mat = A_mat.detach().cpu().numpy()
            return A_mat

        B_vec = torch.matmul(A_mat, m_vec)  # [T x S*3 x 1]
        B_total = B_vec.reshape(T, S, 3)  # [T x S x 3]
        if as_numpy:
            B_total = B_total.detach().cpu().numpy()
        return B_total

    def forward_temporal(self, m_dipoles, r_dipoles):
        """
        Compute the magnetic field at sensor locations due to dipoles over time. The field is returned in uT.

        **Note:** This produces the same results as `forward_linear` when `m_dipoles` and `r_dipoles` are provided.
        However, unlike `forward_linear`, which constructs the linear operator explicitly, this implementation performs
        the computation in a more compact form, potentially reducing memory usage.

        Parameters:
        -----------
        m_dipoles : array-like or torch.Tensor
            Magnetic moments of the dipoles. Should have shape (n_time, n_dipoles, 3) or (n_dipoles, 3).
        r_dipoles : array-like or torch.Tensor
            Positions of the dipoles. Should have shape (n_time, n_dipoles, 3) or (n_dipoles, 3).

        Returns:
        --------
        torch.Tensor
            Magnetic field at the sensor locations. Shape is (n_time, n_sensors, 3).

        """
        if not isinstance(self.r_sensors, torch.Tensor):
            self.r_sensors = torch.tensor(
                self.r_sensors, dtype=torch.float32, device=self.device
            )
        if not isinstance(m_dipoles, torch.Tensor):
            m_dipoles = torch.tensor(
                m_dipoles.copy(), dtype=torch.float32, device=self.device
            )
            logging.debug(
                "Warning: not a tensor. Continuing without tracking gradients."
            )
        if not isinstance(r_dipoles, torch.Tensor):
            r_dipoles = torch.tensor(
                r_dipoles.copy(), dtype=torch.float32, device=self.device
            )
            logging.debug("Not a tensor. Continuing without tracking gradients.")

        assert m_dipoles.shape[-1] == 3 and r_dipoles.shape[-1] == 3

        if m_dipoles.ndim == 1:
            m_dipoles = m_dipoles.reshape((1, 3))
        if m_dipoles.ndim == 2:
            m_dipoles = m_dipoles.reshape((1, -1, 3))
        if r_dipoles.ndim == 1:
            r_dipoles = r_dipoles.reshape((1, 3))
        if r_dipoles.ndim == 2:
            r_dipoles = r_dipoles.reshape((1, -1, 3))

        assert m_dipoles.ndim == 3 and r_dipoles.ndim == 3
        assert m_dipoles.shape[-2] == r_dipoles.shape[-2]

        # Calculate the relative position vectors from each sensor to each dipole at each time point
        r = self.r_sensors.reshape(1, -1, 1, 3) - r_dipoles.reshape(
            r_dipoles.shape[0], 1, -1, 3
        )
        # Reshape m_dipoles for broadcasting
        m_dipoles = m_dipoles.reshape(m_dipoles.shape[0], 1, -1, 3)
        # Magnetic constant in uT
        mu0_4pi = 0.1  # in uT | mu0 = 4pi * 10^-7 H/m
        # Normalize the relative position vectors
        r_norm = torch.norm(
            r, dim=-1, keepdim=True
        )  # [n_time x n_sensors x n_dipoles x 1]
        r_hat = r / r_norm
        # Calculate the dot product
        dot = torch.sum(
            m_dipoles * r_hat, dim=-1, keepdim=True
        )  # [n_time x n_sensors x n_dipoles x 1]
        # Calculate the magnetic field using the formula for the magnetic field of a dipole
        B = mu0_4pi * (3 * r_hat * dot - m_dipoles) / r_norm**3
        # Sum the contributions from all dipoles
        return torch.sum(B, dim=-2)  # [n_time x n_sensors x 3]

