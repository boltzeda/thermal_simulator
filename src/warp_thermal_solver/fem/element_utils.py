
"""
Finite Element Utilities: Shape functions and derivatives.
Device-side functions for Tet4 and Hex8 elements.
"""

import warp as wp

# ============================================================================
# Linear Tetrahedron (Tet4)
# Nodes: 0, 1, 2, 3
# ============================================================================

@wp.func
def tet4_shape_funcs(r: float, s: float, t: float, N: wp.array(dtype=float)):
    """Evaluate Tet4 shape functions at (r,s,t)"""
    # Natural coordinates: r, s, t (0..1)
    # N0 = 1 - r - s - t
    # N1 = r
    # N2 = s
    # N3 = t
    N[0] = 1.0 - r - s - t
    N[1] = r
    N[2] = s
    N[3] = t

@wp.func
def tet4_grad_N(gradients: wp.array(dtype=wp.vec3)):
    """
    Gradients of shape functions with respect to natural coordinates (r,s,t).
    Fixed for linear tet.
    dN/dr, dN/ds, dN/dt
    """
    # dN0 = (-1, -1, -1)
    gradients[0] = wp.vec3(-1.0, -1.0, -1.0)
    # dN1 = (1, 0, 0)
    gradients[1] = wp.vec3(1.0, 0.0, 0.0)
    # dN2 = (0, 1, 0)
    gradients[2] = wp.vec3(0.0, 1.0, 0.0)
    # dN3 = (0, 0, 1)
    gradients[3] = wp.vec3(0.0, 0.0, 1.0)

@wp.func
def tet4_jacobian_det(
    x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3
) -> float:
    """Determinant of Jacobian for mapping global->natural"""
    # J = [x1-x0, x2-x0, x3-x0] matrix columns
    v1 = x1 - x0
    v2 = x2 - x0
    v3 = x3 - x0
    return wp.dot(v1, wp.cross(v2, v3))

@wp.func
def tet4_B_matrix(
    x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3,
    B: wp.array(dtype=wp.vec3) # Output: dN/dx, dN/dy, dN/dz for each node (4)
):
    """
    Compute B-matrix (Physical gradients of shape functions).
    B = J^-T * dN_dxi
    For linear tet, B is constant inside element.
    """
    # Edges
    v1 = x1 - x0 # r direction
    v2 = x2 - x0 # s direction
    v3 = x3 - x0 # t direction
    
    # Volume * 6 = det(J)
    detJ = wp.dot(v1, wp.cross(v2, v3))
    inv_detJ = 1.0 / detJ
    
    # Gradients in global coords correspond to face normals scaled by volume
    # Grad N1 (node 1) ~ cross(v2, v3) / detJ
    g1 = wp.cross(v2, v3) * inv_detJ
    g2 = wp.cross(v3, v1) * inv_detJ
    g3 = wp.cross(v1, v2) * inv_detJ
    g0 = (g1 + g2 + g3) * -1.0
    
    B[0] = g0
    B[1] = g1
    B[2] = g2
    B[3] = g3
    
    return detJ

