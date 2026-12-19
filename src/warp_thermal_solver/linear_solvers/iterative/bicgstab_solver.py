
"""
BiCGStab (Bi-Conjugate Gradient Stabilized) Solver for NVIDIA Warp.
Solves Ax = b for general (non-symmetric) matrices.
"""

import warp as wp
from ..sparse_matrix import SparseMatrix, axpy_kernel, scale_kernel, dot_kernel

class BiCGStabSolver:
    def __init__(self, tol=1e-6, max_iter=1000):
        self.tol = tol
        self.max_iter = max_iter
        
    def solve(self, A: SparseMatrix, b: wp.array, x0=None, preconditioner=None):
        """
        Solves Ax = b using BiCGStab method.
        """
        n = A.n_rows
        device = A.device
        
        # Initialize x
        if x0 is None:
            x = wp.zeros(n, dtype=float, device=device)
        else:
            x = x0
            
        # r = b - Ax
        r = wp.zeros(n, dtype=float, device=device)
        Ax = A.matvec(x)
        wp.copy(r, b)
        wp.launch(axpy_kernel, dim=n, inputs=[Ax, r, -1.0, n], device=device)
        
        # r_tld = r0
        r_tld = wp.zeros(n, dtype=float, device=device)
        wp.copy(r_tld, r)
        
        # Initialize vectors
        p = wp.zeros(n, dtype=float, device=device)
        v = wp.zeros(n, dtype=float, device=device)
        s = wp.zeros(n, dtype=float, device=device)
        t = wp.zeros(n, dtype=float, device=device)
        
        # Auxiliary scalars
        rho_old = float(1.0)
        alpha = float(1.0)
        omega = float(1.0)
        
        norm_r0 = wp.sqrt(self.dot(r, r))
        if norm_r0 < self.tol:
            return x, 0
            
        for k in range(self.max_iter):
            rho = self.dot(r_tld, r)
            
            if rho == 0.0:
                break # Breakdown
            
            if k == 0:
                # p = r
                wp.copy(p, r)
            else:
                beta = (rho / rho_old) * (alpha / omega)
                # p = r + beta * (p - omega * v)
                
                # temp = p - omega * v
                # We can update p in place carefully
                # p = p - omega * v
                wp.launch(axpy_kernel, dim=n, inputs=[v, p, -omega, n], device=device)
                # p = r + beta * p
                wp.launch(scale_kernel, dim=n, inputs=[p, beta, n], device=device)
                wp.launch(axpy_kernel, dim=n, inputs=[r, p, 1.0, n], device=device)
                
            # z = M^-1 p (Preconditioner)
            p_hat = wp.zeros(n, dtype=float, device=device)
            if preconditioner:
                preconditioner.apply(p, p_hat)
            else:
                wp.copy(p_hat, p)
                
            # v = A * p_hat
            v = A.matvec(p_hat)
            
            # alpha = rho / (r_tld, v)
            rv = self.dot(r_tld, v)
            alpha = rho / rv
            
            # s = r - alpha * v
            wp.copy(s, r)
            wp.launch(axpy_kernel, dim=n, inputs=[v, s, -alpha, n], device=device)
            
            # Check norm(s) for early exit
            norm_s = wp.sqrt(self.dot(s, s))
            if norm_s < self.tol * norm_r0:
                # x = x + alpha * p_hat
                wp.launch(axpy_kernel, dim=n, inputs=[p_hat, x, alpha, n], device=device)
                return x, k + 1
                
            # z = M^-1 s
            s_hat = wp.zeros(n, dtype=float, device=device)
            if preconditioner:
                preconditioner.apply(s, s_hat)
            else:
                wp.copy(s_hat, s)
                
            # t = A * s_hat
            t = A.matvec(s_hat)
            
            # omega = (t, s) / (t, t)
            ts = self.dot(t, s)
            tt = self.dot(t, t)
            omega = ts / tt
            
            # x = x + alpha * p_hat + omega * s_hat
            wp.launch(axpy_kernel, dim=n, inputs=[p_hat, x, alpha, n], device=device)
            wp.launch(axpy_kernel, dim=n, inputs=[s_hat, x, omega, n], device=device)
            
            # r = s - omega * t
            wp.copy(r, s)
            wp.launch(axpy_kernel, dim=n, inputs=[t, r, -omega, n], device=device)
            
            # Check convergence
            norm_r = wp.sqrt(self.dot(r, r))
            if norm_r < self.tol * norm_r0:
                return x, k + 1
                
            if omega == 0.0:
                break
                
            rho_old = rho
            
        return x, self.max_iter

    def dot(self, a, b):
        res = wp.zeros(1, dtype=float, device=a.device)
        n = a.shape[0]
        wp.launch(dot_kernel, dim=n, inputs=[a, b, res, n], device=a.device)
        return res.numpy()[0]
