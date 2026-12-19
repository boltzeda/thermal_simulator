
"""
FEM Assembly Kernels for Heat Equation.
Computes local stiffness matrices and assembles global system.
"""

import warp as wp
import numpy as np
from .element_utils import tet4_B_matrix

@wp.kernel
def tet4_local_stiffness(
    nodes: wp.array(dtype=wp.vec3),
    elements: wp.array(dtype=int),
    conductivity_map: wp.array(dtype=float), # Element ID -> k
    element_materials: wp.array(dtype=int),  # Element ID -> Material ID
    K_local: wp.array(dtype=float), # (N_elems, 16) flattened 4x4
    volumes: wp.array(dtype=float),
    num_elements: int
):
    """
    Compute 4x4 Local Stiffness Matrix for Conduction:
    K_local = integral(B^T * k * B) dV
    For Tet4, B is constant.
    K = (B^T * k * B) * Volume
    """
    tid = wp.tid()
    if tid < num_elements:
        # Get nodes indices (stride 4)
        n0_idx = elements[tid * 4 + 0]
        n1_idx = elements[tid * 4 + 1]
        n2_idx = elements[tid * 4 + 2]
        n3_idx = elements[tid * 4 + 3]
        
        # Get coords
        x0 = nodes[n0_idx]
        x1 = nodes[n1_idx]
        x2 = nodes[n2_idx]
        x3 = nodes[n3_idx]
        
        # Validate conductivity ID
        mat_id = element_materials[tid]
        if mat_id < 0 or mat_id >= conductivity_map.shape[0]:
             # Print functionality might be limited on older Warp versions or restricted environments, but let's try.
             # Or set a flag? 
             # Safe fallback
             k = 0.0
        else:
             k = conductivity_map[mat_id]
        
        # Compute Gradients (B Matrix)
        # B[i] = grad(N_i)
        
        # Edges
        v1 = x1 - x0
        v2 = x2 - x0
        v3 = x3 - x0
        
        # Volume * 6 = det(J)
        detJ = wp.dot(v1, wp.cross(v2, v3))
        
        # Check degenerate
        if wp.abs(detJ) < 1e-12:
            # Degenerate element
            volumes[tid] = 0.0
            # Write zeros to K to avoid NaNs
            for i in range(16):
                K_local[tid * 16 + i] = 0.0
            return

        inv_detJ = 1.0 / detJ
        volume = wp.abs(detJ) / 6.0
        volumes[tid] = volume
        
        # Gradients
        g1 = wp.cross(v2, v3) * inv_detJ
        g2 = wp.cross(v3, v1) * inv_detJ
        g3 = wp.cross(v1, v2) * inv_detJ
        g0 = (g1 + g2 + g3) * -1.0
        
        # K_ij = (B[i] . B[j]) * k * volume
        
        # Row 0
        K_local[tid * 16 + 0] = wp.dot(g0, g0) * k * volume
        K_local[tid * 16 + 1] = wp.dot(g0, g1) * k * volume
        K_local[tid * 16 + 2] = wp.dot(g0, g2) * k * volume
        K_local[tid * 16 + 3] = wp.dot(g0, g3) * k * volume
        
        # Row 1
        K_local[tid * 16 + 4] = wp.dot(g1, g0) * k * volume
        K_local[tid * 16 + 5] = wp.dot(g1, g1) * k * volume
        K_local[tid * 16 + 6] = wp.dot(g1, g2) * k * volume
        K_local[tid * 16 + 7] = wp.dot(g1, g3) * k * volume
        
        # Row 2
        K_local[tid * 16 + 8] = wp.dot(g2, g0) * k * volume
        K_local[tid * 16 + 9] = wp.dot(g2, g1) * k * volume
        K_local[tid * 16 + 10] = wp.dot(g2, g2) * k * volume
        K_local[tid * 16 + 11] = wp.dot(g2, g3) * k * volume
        
        # Row 3
        K_local[tid * 16 + 12] = wp.dot(g3, g0) * k * volume
        K_local[tid * 16 + 13] = wp.dot(g3, g1) * k * volume
        K_local[tid * 16 + 14] = wp.dot(g3, g2) * k * volume
        K_local[tid * 16 + 15] = wp.dot(g3, g3) * k * volume

@wp.kernel
def assemble_global_matrix_csr(
    elements: wp.array(dtype=int),
    K_local: wp.array(dtype=float),
    row_starts: wp.array(dtype=int),
    col_indices: wp.array(dtype=int),
    global_values: wp.array(dtype=float),
    num_elements: int
):
    """
    Add local contributions to Global CSR Matrix.
    Note: Requires pre-built sparsity pattern map (element local -> global CSR index)
    This is complex on GPU without atomic float add.
    
    Simplified approach (Atomic Add):
    We rely on pre-computed indices telling us where K_local[e, i, j] goes in Global values array.
    """
    # This requires constructing a map: (elem, local_node_i, local_node_j) -> global_csr_index
    # For now, we assume user implementation handles the graph on CPU and passes the mapping.
    pass

@wp.kernel
def assemble_heat_source(
    elements: wp.array(dtype=int),
    heat_source_map: wp.array(dtype=float), # Element ID -> Q [W/m3]
    element_sources: wp.array(dtype=int),   # Element ID -> Source ID (-1 if none)
    volumes: wp.array(dtype=float),
    global_force: wp.array(dtype=float),    # F vector
    num_elements: int
):
    """
    Assemble Heat Source Load Vector F.
    F_local = integral(N^T * Q) dV
    For Tet4/Const Q: F_i = Q * V / 4
    """
    tid = wp.tid()
    if tid < num_elements:
        source_id = element_sources[tid]
        if source_id >= 0:
            Q = heat_source_map[source_id]
            vol = volumes[tid]
            f_val = Q * vol * 0.25 # Distribute equally to 4 nodes
            
            # Atomic add to global vector
            for i in range(4):
                node_idx = elements[tid * 4 + i]
                wp.atomic_add(global_force, node_idx, f_val)


@wp.kernel
def tri3_local_convection(
    nodes: wp.array(dtype=wp.vec3),
    elements: wp.array(dtype=int),
    h_map: wp.array(dtype=float),       # Boundary ID -> h
    t_ext_map: wp.array(dtype=float),   # Boundary ID -> T_ext
    boundary_ids: wp.array(dtype=int),  # Facet ID -> Boundary ID
    K_local_surf: wp.array(dtype=float), # (N_faces, 9) flat 3x3
    F_local_surf: wp.array(dtype=float), # (N_faces, 3) flat 3
    num_faces: int
):
    """
    Compute Local Convection Contributions.
    Robin BC: -k dn/dn = h(T - T_inf)
    Weak form adds: + integral(h * N_i * N_j) dS to K
                    + integral(h * T_inf * N_i) dS to F
    """
    tid = wp.tid()
    if tid < num_faces:
        # Node indices
        n0 = elements[tid * 3 + 0]
        n1 = elements[tid * 3 + 1]
        n2 = elements[tid * 3 + 2]
        
        # Coords
        x0 = nodes[n0]
        x1 = nodes[n1]
        x2 = nodes[n2]
        
        # Parameters
        bid = boundary_ids[tid]
        h = h_map[bid]
        t_ext = t_ext_map[bid]
        
        # Area of triangle
        # Area = 0.5 * |(x1-x0) x (x2-x0)|
        edge1 = x1 - x0
        edge2 = x2 - x0
        cross_prod = wp.cross(edge1, edge2)
        area = 0.5 * wp.length(cross_prod)
        
        # 1. Stiffness Contribution (Mass Matrix scaled by h)
        # M_ij = integral(N_i N_j) dS
        # For linear triangle:
        # diagonal (i=i): area / 6
        # off-diag (i!=j): area / 12
        
        val_diag = h * area / 6.0
        val_off = h * area / 12.0
        
        for i in range(3):
            for j in range(3):
                val = val_diag if i == j else val_off
                K_local_surf[tid * 9 + (i * 3 + j)] = val
                
        # 2. Load Contribution
        # F_i = integral(h * T_inf * N_i) dS
        #     = h * T_inf * integral(N_i) dS
        #     = h * T_inf * area / 3
        
        f_val = h * t_ext * area / 3.0
        for i in range(3):
            F_local_surf[tid * 3 + i] = f_val
