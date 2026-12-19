
"""
FEM Heat Information Solver.
Solves -Div(k Grad T) = Q on GPU.
"""

import warp as wp
import numpy as np
import scipy.sparse as sp
from .mesh import FEMMesh
from .assembly import tet4_local_stiffness, assemble_heat_source
from ..linear_solvers import SparseMatrix, CGSolver, CholeskySolver, JacobiPreconditioner

class FEMHeatSolver:
    def __init__(self, mesh: FEMMesh):
        self.mesh = mesh
        self.device = mesh.device
        
        # Material properties
        # Map: Material Name -> ID (int)
        self.materials = {}
        # List of k values indexed by ID
        self.conductivities = []
        
        # Heat Sources
        # Map: Source Name -> Q (W/m3)
        self.heat_sources = {}
        
        # Internal State
        self.element_material_ids = wp.zeros(mesh.n_elements, dtype=int, device=self.device)
        self.element_source_ids = wp.full(mesh.n_elements, -1, dtype=int, device=self.device)
        
        # System
        self.K_global = None # SparseMatrix
        self.F_global = None # wp.array (Load vector)
        self.temperature = wp.zeros(mesh.n_nodes, dtype=float, device=self.device)
        
    def add_material(self, name, k):
        """Register a material with conductivity k [W/mK]"""
        mat_id = len(self.conductivities)
        self.materials[name] = mat_id
        self.conductivities.append(k)
        
    def set_element_material(self, element_indices, material_name):
        """Assign material to specific elements"""
        if material_name not in self.materials:
            raise ValueError(f"Unknown material: {material_name}")
        mat_id = self.materials[material_name]
        
        # Copy to Warp array (inefficient for many small calls, good for bulk)
        # For efficiency, we update a CPU buffer and upload later, but here we do direct.
        # Assuming element_indices is a list or numpy array
        indices_np = np.array(element_indices, dtype=np.int32)
        indices_wp = wp.array(indices_np, dtype=int, device=self.device)
        
        # Launch kernel or use slice? Warp slicing is limited.
        # Simple memset kernel
        wp.launch(
            kernel=set_ids_kernel,
            dim=len(indices_np),
            inputs=[self.element_material_ids, indices_wp, mat_id],
            device=self.device
        )
        
    def add_heat_source(self, name, Q):
        """Register heat source Q [W/m3]"""
        source_id = len(self.heat_sources)
        self.heat_sources[name] = Q # Store Q value directly or in list?
        # Actually need list for GPU map
        # Redesign: heat_sources_list
        if not hasattr(self, 'heat_source_values'):
            self.heat_source_values = []
            
        self.heat_source_values.append(Q)
        return source_id
        
    def set_element_source(self, element_indices, source_id):
        indices_np = np.array(element_indices, dtype=np.int32)
        indices_wp = wp.array(indices_np, dtype=int, device=self.device)
        
        wp.launch(
            kernel=set_ids_kernel,
            dim=len(indices_np),
            inputs=[self.element_source_ids, indices_wp, source_id],
            device=self.device
        )

    def assemble(self):
        """Build Global K and F"""
        n_elems = self.mesh.n_elements
        n_nodes = self.mesh.n_nodes
        
        # 1. Compute Local K [N_elems, 16]
        # Upload conductivity map
        k_map = wp.array(np.array(self.conductivities, dtype=np.float32), dtype=float, device=self.device)
        
        K_local_flat = wp.zeros(n_elems * 16, dtype=float, device=self.device)
        volumes = wp.zeros(n_elems, dtype=float, device=self.device)
        
        wp.launch(
            kernel=tet4_local_stiffness,
            dim=n_elems,
            inputs=[
                self.mesh.nodes,
                self.mesh.elements_flat,
                k_map,
                self.element_material_ids,
                K_local_flat,
                volumes,
                n_elems
            ],
            device=self.device
        )
        
        # 2. Assemble Global K (Sparse)
        # For simplicity in this demo, we do assembly on CPU via SciPy then convert back to GPU.
        # Full GPU assembly (graph coloring/atomic) is complex to implement from scratch in one go.
        # Optimization: Build structure once.
        
        # 2. Assemble Global K (Sparse)
        print("Assembling K on Host...")
        
        # Volume Terms
        K_local_np = K_local_flat.numpy().reshape(n_elems, 4, 4)
        elements_np = self.mesh.elements_flat.numpy().reshape(n_elems, 4)
        
        rows_exp = np.repeat(elements_np, 4, axis=1).reshape(n_elems, 16)
        cols_exp = np.tile(elements_np, (1, 4)).reshape(n_elems, 16)
        data_exp = K_local_np.reshape(n_elems, 16)
        
        all_rows = [rows_exp.flatten()]
        all_cols = [cols_exp.flatten()]
        all_data = [data_exp.flatten()]
        
        # 3. Assemble Force Vector F (Volume)
        self.F_global = wp.zeros(n_nodes, dtype=float, device=self.device)
        self.F_global.zero_()
        
        if hasattr(self, 'heat_source_values') and self.heat_source_values:
            q_map = wp.array(np.array(self.heat_source_values, dtype=np.float32), dtype=float, device=self.device)
            wp.launch(
                kernel=assemble_heat_source,
                dim=n_elems,
                inputs=[self.mesh.elements_flat, q_map, self.element_source_ids, volumes, self.F_global, n_elems],
                device=self.device
            )

        # 4. Integrate Convection (Surface Terms)
        if hasattr(self, 'convection_bcs') and self.convection_bcs and self.mesh.n_faces > 0:
            print("Applying Convection BCs...")
            n_faces = self.mesh.n_faces
            
            # Prepare Maps 
            max_id = max(self.convection_bcs.keys()) if self.convection_bcs else 0
            h_map_np = np.zeros(max_id + 1, dtype=np.float32)
            t_ext_map_np = np.zeros(max_id + 1, dtype=np.float32)
            
            for bid, (h, t_ext) in self.convection_bcs.items():
                h_map_np[bid] = h
                t_ext_map_np[bid] = t_ext
                
            h_map_wp = wp.array(h_map_np, dtype=float, device=self.device)
            t_ext_map_wp = wp.array(t_ext_map_np, dtype=float, device=self.device)
            
            K_surf_flat = wp.zeros(n_faces * 9, dtype=float, device=self.device)
            F_surf_flat = wp.zeros(n_faces * 3, dtype=float, device=self.device)
            
            from .assembly import tri3_local_convection
            wp.launch(
                kernel=tri3_local_convection,
                dim=n_faces,
                inputs=[self.mesh.nodes, self.mesh.faces_flat, h_map_wp, t_ext_map_wp, self.mesh.boundary_ids, K_surf_flat, F_surf_flat, n_faces],
                device=self.device
            )
            
            # Accumulate F (Surface)
            F_surf_np = F_surf_flat.numpy().reshape(n_faces, 3)
            faces_np = self.mesh.faces_flat.numpy().reshape(n_faces, 3)
            F_global_np = self.F_global.numpy()
            np.add.at(F_global_np, faces_np.flatten(), F_surf_np.flatten()) # Flatten for safety
            self.F_global = wp.array(F_global_np, dtype=float, device=self.device)
            
            # Accumulate K (Surface)
            K_surf_np = K_surf_flat.numpy().reshape(n_faces, 9)
            
            rows_surf = np.repeat(faces_np, 3, axis=1).reshape(n_faces, 9)
            cols_surf = np.tile(faces_np, (1, 3)).reshape(n_faces, 9)
            
            all_rows.append(rows_surf.flatten())
            all_cols.append(cols_surf.flatten())
            all_data.append(K_surf_np.flatten())

        # Construct Final K_global
        final_rows = np.concatenate(all_rows)
        final_cols = np.concatenate(all_cols)
        final_data = np.concatenate(all_data)
        
        K_coo = sp.coo_matrix((final_data, (final_rows, final_cols)), shape=(n_nodes, n_nodes))
        self.K_global = SparseMatrix.from_scipy(K_coo, device=str(self.device))
            
    def add_convection(self, boundary_id, h, t_ext):
        if not hasattr(self, 'convection_bcs'):
            self.convection_bcs = {} # Map: ID -> (h, T)
        self.convection_bcs[boundary_id] = (h, t_ext)

    def solve(self, method="cg"):
        """Solve Linear System"""
        # Guess Initial Temperature (Ambient) to improve convergence
        t_init = 0.0
        if hasattr(self, 'convection_bcs') and self.convection_bcs:
             t_init = next(iter(self.convection_bcs.values()))[1]
             
        # Create valid initial guess array
        x0 = wp.full(self.mesh.n_nodes, t_init, dtype=float, device=self.device)

        if method == "cg":
            solver = CGSolver(tol=1e-6, max_iter=2000)
            prec = JacobiPreconditioner(self.K_global)
            self.temperature, iters = solver.solve(self.K_global, self.F_global, x0=x0, preconditioner=prec)
            print(f"Solved in {iters} iterations.")
        elif method == "cholesky" or method == "direct":
            solver = CholeskySolver()
            self.temperature = solver.solve(self.K_global, self.F_global) # Direct solver doesn't use guess
            print("Solved with Cholesky.")
        elif method == "bicgstab":
            from ..linear_solvers.iterative.bicgstab_solver import BiCGStabSolver
            solver = BiCGStabSolver() 
            # Check args for preconditioner?
            prec = JacobiPreconditioner(self.K_global)
            self.temperature, iters = solver.solve(self.K_global, self.F_global, preconditioner=prec)
            print(f"Solved with BiCGStab in {iters} iterations.")
            
        return self.temperature

@wp.kernel
def set_ids_kernel(
    array: wp.array(dtype=int),
    indices: wp.array(dtype=int),
    val: int
):
    tid = wp.tid()
    idx = indices[tid]
    array[idx] = val

