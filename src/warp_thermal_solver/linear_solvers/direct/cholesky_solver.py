
"""
Direct Solver using NVIDIA cuSolver (via CuPy).
"""

import warp as wp
import warp as wp
import time

try:
    import cupy as cp
    import cupyx.scipy.sparse.linalg as cpx_linalg
    import cupyx.scipy.sparse as cpx_sparse
    _CUPY_AVAILABLE = True
except ImportError:
    cp = None
    cpx_linalg = None
    cpx_sparse = None
    _CUPY_AVAILABLE = False

try:
    import torch
    _TORCH_AVAILABLE = torch.cuda.is_available()
except ImportError:
    torch = None
    _TORCH_AVAILABLE = False

from ..sparse_matrix import SparseMatrix

class CholeskySolver:
    def __init__(self):
        # We prefer Torch or CuPy for GPU, else CPU
        pass
        
    def solve(self, A: SparseMatrix, b: wp.array):
        """
        Solves Ax = b using Cholesky/Direct decomposition.
        Priority:
        1. PyTorch (Dense GPU) - Robust for small/medium meshes
        2. CuPy (Sparse GPU) - If available
        3. SciPy (Sparse CPU) - Fallback
        """
        
        # 1. Try PyTorch (Dense Cholesky/Solve)
        if _TORCH_AVAILABLE:
            try:
                # Warp -> Torch (Zero Copy usually, or easy generic copy)
                # A is sparse. Convert to dense for Torch for robustness on small meshes.
                # For large meshes, this dense conversion is bad (O(N^2) memory), 
                # but for 3000 nodes (36MB) it's instant and safe.
                
                n = A.n_rows
                device = wp.device_to_torch(b.device)
                
                # Build Indices
                row_ptr = wp.to_torch(A.row_ptr)
                col_idx = wp.to_torch(A.col_idx)
                values  = wp.to_torch(A.values)
                
                # Construct Sparse Tensor
                indices = torch.stack([
                    torch.repeat_interleave(torch.arange(n, device=device), row_ptr[1:] - row_ptr[:-1]),
                    col_idx.long()
                ])
                
                # Create Sparse Matrix
                A_sp = torch.sparse_csr_tensor(
                    crow_indices=row_ptr.long(),
                    col_indices=col_idx.long(),
                    values=values,
                    size=(n, n),
                    device=device
                )
                
                # Convert to Dense for robust LU/Cholesky (Current torch sparse solve is limited)
                A_dense = A_sp.to_dense()
                b_torch = wp.to_torch(b).view(-1, 1)
                
                # Solve A * x = b
                # using solve (LU) is generally safer than cholesky unless we guarantee SPD numerical stability
                x_torch = torch.linalg.solve(A_dense, b_torch)
                
                # Result
                return wp.from_torch(x_torch.flatten())
                
            except Exception as e:
                print(f"PyTorch Solver failed ({e}). Trying next...")

        # 2. Try CuPy
        if _CUPY_AVAILABLE:
            try:
                row_ptr_cp = cp.asarray(A.row_ptr)
                col_idx_cp = cp.asarray(A.col_idx)
                values_cp = cp.asarray(A.values)
                
                A_cupy = cpx_sparse.csr_matrix(
                    (values_cp, col_idx_cp, row_ptr_cp),
                    shape=(A.n_rows, A.n_cols)
                )
                
                b_cupy = cp.asarray(b)
                x_cupy = cpx_linalg.spsolve(A_cupy, b_cupy)
                return wp.from_cupy(x_cupy)
                
            except Exception as e:
                print(f"CuPy Solver failed ({e}). Falling back to CPU/SciPy...")
        
        # 3. CPU Fallback
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
        
        # Warp -> Numpy
        row_ptr = A.row_ptr.numpy()
        col_idx = A.col_idx.numpy()
        values = A.values.numpy()
        
        A_scipy = sp.csr_matrix(
            (values, col_idx, row_ptr),
            shape=(A.n_rows, A.n_cols)
        )
        
        b_np = b.numpy()
        
        # Solve
        x_np = spla.spsolve(A_scipy, b_np)
        
        # Numpy -> Warp
        return wp.array(x_np, dtype=float, device=b.device)

class LUSolver(CholeskySolver):
    """
    Direct solver using LU decomposition (aliases CholeskySolver for now as logic is unified).
    """
    pass

