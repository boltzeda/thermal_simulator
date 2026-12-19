
"""
Conjugate Gradient (CG) Solver for NVIDIA Warp.
Solves Ax = b for Symmetric Positive Definite matrices.
"""

import warp as wp
from ..sparse_matrix import SparseMatrix, axpy_kernel, scale_kernel

@wp.kernel
def dot_kernel(
    a: wp.array(dtype=float),
    b: wp.array(dtype=float),
    result: wp.array(dtype=float),
    n: int
):
    """Parallel reduction dot product (atomic add)"""
    tid = wp.tid()
    if tid < n:
        val = a[tid] * b[tid]
        wp.atomic_add(result, 0, val)

@wp.kernel
def copy_kernel(
    src: wp.array(dtype=float),
    dst: wp.array(dtype=float),
    n: int
):
    tid = wp.tid()
    if tid < n:
        dst[tid] = src[tid]

class CGSolver:
    def __init__(self, tol=1e-6, max_iter=1000):
        self.tol = tol
        self.max_iter = max_iter
        
    def solve(self, A: SparseMatrix, b: wp.array, x0=None, preconditioner=None):
        """
        Solves Ax = b using Conjugate Gradient method.
        """
        n = A.n_rows
        device = A.device
        
        # Initialize x
        if x0 is None:
            x = wp.zeros(n, dtype=float, device=device)
        else:
            x = x0 # Assuming x0 is a Warp array copy
            
        # Residual r = b - Ax
        r = wp.zeros(n, dtype=float, device=device)
        Ax = A.matvec(x)
        
        # r = b - Ax  => r = b + (-1)*Ax
        wp.copy(r, b)
        wp.launch(axpy_kernel, dim=n, inputs=[Ax, r, -1.0, n], device=device)
        
        # z = M^-1 r (Preconditioner apply)
        z = wp.zeros(n, dtype=float, device=device)
        if preconditioner:
            preconditioner.apply(r, z)
        else:
            wp.copy(z, r) # Identity preconditioner
            
        # p = z
        p = wp.zeros(n, dtype=float, device=device)
        wp.copy(p, z)
        
        # rz = dot(r, z)
        rz_old = self.dot(r, z)
        
        # Initial residual check
        norm_r0 = wp.sqrt(self.dot(r, r))
        if norm_r0 < self.tol:
            return x, 0
            
        for k in range(self.max_iter):
            # Ap = A * p
            Ap = A.matvec(p)
            
            # alpha = (r, z) / (p, Ap)
            pAp = self.dot(p, Ap)
            
            if pAp == 0.0:
                break # Breakdown
                
            alpha = rz_old / pAp
            
            # x = x + alpha * p
            wp.launch(axpy_kernel, dim=n, inputs=[p, x, alpha, n], device=device)
            
            # r = r - alpha * Ap
            wp.launch(axpy_kernel, dim=n, inputs=[Ap, r, -alpha, n], device=device)
            
            # Check convergence
            norm_r = wp.sqrt(self.dot(r, r))
            if norm_r < self.tol * norm_r0:
                return x, k + 1
                
            # z = M^-1 r
            if preconditioner:
                preconditioner.apply(r, z)
            else:
                wp.copy(z, r)
                
            # beta = (r_new, z_new) / (r_old, z_old)
            rz_new = self.dot(r, z)
            beta = rz_new / rz_old
            rz_old = rz_new
            
            # p = z + beta * p
            # p = scale(p, beta) + z
            # First scale p by beta
            wp.launch(scale_kernel, dim=n, inputs=[p, beta, n], device=device)
            # Then add z
            wp.launch(axpy_kernel, dim=n, inputs=[z, p, 1.0, n], device=device)
            
        return x, self.max_iter

    def dot(self, a, b):
        """Helper to compute dot product"""
        n = a.shape[0]
        # In Warp, atomic add on a zero-initialized array
        # Create a small scalar array for reduction
        res = wp.zeros(1, dtype=float, device=a.device)
        wp.launch(dot_kernel, dim=n, inputs=[a, b, res, n], device=a.device)
        
        # Copy back to CPU to read value
        # This is a sync point, but needed for control flow
        return res.numpy()[0]
