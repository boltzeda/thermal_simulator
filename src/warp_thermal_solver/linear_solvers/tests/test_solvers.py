
"""
Verification script for GPU Linear Solvers (Warp/CuPy)
Compares results against SciPy (CPU).
"""

import warp as wp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import unittest
from linear_solvers import SparseMatrix, CGSolver, BiCGStabSolver, CholeskySolver, LUSolver, JacobiPreconditioner

wp.init()

class TestGPUSolvers(unittest.TestCase):
    def setUp(self):
        # Create a Symmetric Positive Definite matrix (Poisson 1D)
        n = 100
        data = np.ones(n) * 2.0
        off_diag = np.ones(n-1) * -1.0
        self.A_spd = sp.diags([off_diag, data, off_diag], [-1, 0, 1], format='csr')
        self.b = np.ones(n)
        
        # Create a non-symmetric matrix
        self.A_gen = sp.diags([off_diag, data, off_diag], [-1, 0, 1], format='csr')
        self.A_gen[0, 1] = 10.0 # breakage of symmetry
        
    def test_sparse_matrix_spmv(self):
        print("\nTesting SpMV...")
        A_gpu = SparseMatrix.from_scipy(self.A_spd)
        x_cpu = np.random.rand(self.A_spd.shape[0])
        x_gpu = wp.array(x_cpu, dtype=float, device="cuda")
        
        y_gpu = A_gpu.matvec(x_gpu)
        y_cpu_expected = self.A_spd @ x_cpu
        
        y_gpu_np = y_gpu.numpy()
        error = np.linalg.norm(y_gpu_np - y_cpu_expected)
        print(f"SpMV Error: {error:.2e}")
        self.assertTrue(error < 1e-5)

    def test_cg_solver(self):
        print("\nTesting CG Solver (SPD)...")
        A_gpu = SparseMatrix.from_scipy(self.A_spd)
        b_gpu = wp.array(self.b, dtype=float, device="cuda")
        
        solver = CGSolver(tol=1e-8, max_iter=1000)
        x_gpu, iters = solver.solve(A_gpu, b_gpu)
        
        x_ref = spla.cg(self.A_spd, self.b)[0]
        error = np.linalg.norm(x_gpu.numpy() - x_ref)
        print(f"CG Error: {error:.2e} (iters: {iters})")
        self.assertTrue(error < 1e-4)
        
    def test_cg_preconditioned(self):
        print("\nTesting CG Solver with Jacobi Preconditioner...")
        A_gpu = SparseMatrix.from_scipy(self.A_spd)
        b_gpu = wp.array(self.b, dtype=float, device="cuda")
        prec = JacobiPreconditioner(A_gpu)
        
        solver = CGSolver(tol=1e-8, max_iter=1000)
        x_gpu, iters = solver.solve(A_gpu, b_gpu, preconditioner=prec)
        
        x_ref = spla.cg(self.A_spd, self.b)[0]
        error = np.linalg.norm(x_gpu.numpy() - x_ref)
        print(f"Precond CG Error: {error:.2e} (iters: {iters})")
        self.assertTrue(error < 1e-4)

    def test_bicgstab_solver(self):
        print("\nTesting BiCGStab Solver (General)...")
        A_gpu = SparseMatrix.from_scipy(self.A_gen)
        b_gpu = wp.array(self.b, dtype=float, device="cuda")
        
        solver = BiCGStabSolver(tol=1e-8, max_iter=1000)
        x_gpu, iters = solver.solve(A_gpu, b_gpu)
        
        x_ref = spla.bicgstab(self.A_gen, self.b)[0]
        error = np.linalg.norm(x_gpu.numpy() - x_ref)
        print(f"BiCGStab Error: {error:.2e} (iters: {iters})")
        self.assertTrue(error < 1e-4)

    def test_direct_cholesky(self):
        print("\nTesting Cholesky Solver (CuPy backend)...")
        A_gpu = SparseMatrix.from_scipy(self.A_spd)
        b_gpu = wp.array(self.b, dtype=float, device="cuda")
        
        solver = CholeskySolver()
        x_gpu = solver.solve(A_gpu, b_gpu)
        
        x_ref = spla.spsolve(self.A_spd, self.b)
        error = np.linalg.norm(x_gpu.numpy() - x_ref)
        print(f"Cholesky Error: {error:.2e}")
        self.assertTrue(error < 1e-4)

if __name__ == "__main__":
    unittest.main()
