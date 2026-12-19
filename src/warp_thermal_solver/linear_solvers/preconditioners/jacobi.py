
"""
Preconditioners for Iterative Solvers using NVIDIA Warp.
"""

import warp as wp
from ..sparse_matrix import SparseMatrix

@wp.kernel
def jacobi_apply_kernel(
    r: wp.array(dtype=float),
    inv_diag: wp.array(dtype=float),
    z: wp.array(dtype=float),
    n: int
):
    """
    Apply Jacobi preconditioner: z = M^-1 * r
    M^-1 is the inverse diagonal.
    """
    tid = wp.tid()
    if tid < n:
        z[tid] = r[tid] * inv_diag[tid]

class Preconditioner:
    def apply(self, r, z=None):
        raise NotImplementedError

class JacobiPreconditioner(Preconditioner):
    def __init__(self, A: SparseMatrix):
        self.n = A.n_rows
        self.device = A.device
        self.inv_diag = wp.zeros(self.n, dtype=float, device=self.device)
        
        # Extract inverse diagonal
        # We need a custom kernel to extract diagonal from CSR
        wp.launch(
            kernel=extract_inv_diag_kernel,
            dim=self.n,
            inputs=[A.row_ptr, A.col_idx, A.values, self.inv_diag, self.n],
            device=self.device
        )
        
    def apply(self, r, z=None):
        if z is None:
            z = wp.zeros(self.n, dtype=float, device=self.device)
            
        wp.launch(
            kernel=jacobi_apply_kernel,
            dim=self.n,
            inputs=[r, self.inv_diag, z, self.n],
            device=self.device
        )
        return z

@wp.kernel
def extract_inv_diag_kernel(
    row_ptr: wp.array(dtype=int),
    col_idx: wp.array(dtype=int),
    values: wp.array(dtype=float),
    inv_diag: wp.array(dtype=float),
    n: int
):
    row = wp.tid()
    if row < n:
        row_start = row_ptr[row]
        row_end = row_ptr[row + 1]
        
        diag_val = float(1.0)
        
        for i in range(row_start, row_end):
            col = col_idx[i]
            if col == row:
                diag_val = values[i]
                break
        
        # Avoid division by zero
        if abs(diag_val) > 1e-12:
            inv_diag[row] = 1.0 / diag_val
        else:
            inv_diag[row] = 1.0  # Fallback to identity for zero diagonal

