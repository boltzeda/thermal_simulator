
"""
Sparse Matrix Implementation for NVIDIA Warp.
Uses CSR (Compressed Sparse Row) format for GPU acceleration.
"""

import warp as wp
import numpy as np
import scipy.sparse as sp

@wp.kernel
def spmv_kernel_csr(
    row_ptr: wp.array(dtype=int),
    col_idx: wp.array(dtype=int),
    values: wp.array(dtype=float),
    x: wp.array(dtype=float),
    y: wp.array(dtype=float),
    num_rows: int
):
    """
    Computes y = A * x for CSR matrix on GPU.
    One thread per row.
    """
    row = wp.tid()
    
    if row < num_rows:
        row_start = row_ptr[row]
        row_end = row_ptr[row + 1]
        
        sum_val = float(0.0)
        
        for i in range(row_start, row_end):
            col = col_idx[i]
            val = values[i]
            sum_val += val * x[col]
            
        y[row] = sum_val

@wp.kernel
def scale_kernel(
    x: wp.array(dtype=float),
    alpha: float,
    n: int
):
    tid = wp.tid()
    if tid < n:
        x[tid] = x[tid] * alpha

@wp.kernel
def axpy_kernel(
    x: wp.array(dtype=float),
    y: wp.array(dtype=float),
    alpha: float,
    n: int
):
    tid = wp.tid()
    if tid < n:
        y[tid] = alpha * x[tid] + y[tid]

@wp.kernel
def dot_kernel(
    x: wp.array(dtype=float),
    y: wp.array(dtype=float),
    result: wp.array(dtype=float),
    n: int
):
    """Atomic add based dot product (naive)"""
    tid = wp.tid()
    if tid < n:
        val = x[tid] * y[tid]
        wp.atomic_add(result, 0, val)

class SparseMatrix:
    def __init__(self, n_rows, n_cols, device="cuda"):
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.nnz = 0
        self.device = device
        
        # Warp arrays
        self.row_ptr = None
        self.col_idx = None
        self.values = None
        
    @classmethod
    def from_scipy(cls, A_scipy, device="cuda"):
        """Create from scipy.sparse matrix (CSR format preferred)"""
        if not sp.isspmatrix_csr(A_scipy):
            A_scipy = A_scipy.tocsr()
            
        n_rows, n_cols = A_scipy.shape
        matrix = cls(n_rows, n_cols, device)
        matrix.nnz = A_scipy.nnz
        
        # Transfer data to GPU
        matrix.row_ptr = wp.array(A_scipy.indptr, dtype=int, device=device)
        matrix.col_idx = wp.array(A_scipy.indices, dtype=int, device=device)
        matrix.values = wp.array(A_scipy.data, dtype=float, device=device)
        
        return matrix
        
    def matvec(self, x, y=None):
        """
        Matrix-vector multiplication: y = A * x
        x: input Warp array
        y: output Warp array (optional)
        """
        if y is None:
            y = wp.zeros(self.n_rows, dtype=float, device=self.device)
            
        wp.launch(
            kernel=spmv_kernel_csr,
            dim=self.n_rows,
            inputs=[self.row_ptr, self.col_idx, self.values, x, y, self.n_rows],
            device=self.device
        )
        return y
    
    def to_scipy(self):
        """Convert back to scipy sparse matrix (for detailed inspection/fallback)"""
        row_ptr = self.row_ptr.numpy()
        col_idx = self.col_idx.numpy()
        values = self.values.numpy()
        
        return sp.csr_matrix((values, col_idx, row_ptr), shape=(self.n_rows, self.n_cols))

