
"""
FEM Mesh Data Structure for NVIDIA Warp.
Supports unstructured grids (Tet4, Hex8) for FEM assembly.
"""

import warp as wp
import numpy as np

class FEMMesh:
    def __init__(self, nodes, elements, element_type="tet4", device="cuda"):
        """
        nodes: (N_nodes, 3) float32 array of coordinates
        elements: (N_elements, nodes_per_elem) int32 array of connectivity
        element_type: "tet4" (4 nodes) or "hex8" (8 nodes)
        """
        self.device = device
        self.element_type = element_type
        
        # Validate inputs
        if element_type == "tet4":
            self.nodes_per_elem = 4
        elif element_type == "hex8":
            self.nodes_per_elem = 8
        else:
            raise ValueError(f"Unsupported element type: {element_type}")
            
        self.n_nodes = len(nodes)
        self.n_elements = len(elements)
        
        # Warp arrays
        self.nodes = wp.array(nodes, dtype=wp.vec3, device=device)
        self.elements = wp.array(elements, dtype=int, device=device)  # Flattened if needed or 2D handled by stride?
        # Warp usually handles 2D arrays if shape is fixed or flatten it.
        # For simplicity in kernels, we often use a flattened array and stride.
        self.elements_flat = wp.array(elements.flatten(), dtype=int, device=device)
        
        # Physical groups (for BCs and Materials)
        # Map: Group ID -> List of Element Indices
        self.physical_groups = {} 
        
        # Boundary groups
        # Map: Group ID -> List of Surface Elements (e.g. triangles for tets)
        self.boundary_groups = {}

    def add_physical_group(self, group_id, element_indices):
        """Register a physical volume group (e.g. Copper, FR4)"""
        self.physical_groups[group_id] = wp.array(element_indices, dtype=int, device=self.device)
        
    def add_boundary_group(self, group_id, boundary_elements):
        """
        Register a physical boundary group (e.g. Convection Surface)
        boundary_elements: (N_faces, nodes_per_face) connectivity
        """
        self.boundary_groups[group_id] = wp.array(boundary_elements, dtype=int, device=self.device)

    def set_boundary_mesh(self, faces, boundary_ids):
        """
        Register surface mesh for boundary conditions.
        faces: (M, 3) int array of node indices
        boundary_ids: (M,) int array of Physical Boundary IDs
        """
        self.n_faces = len(faces)
        self.faces = wp.array(faces, dtype=int, device=self.device)
        self.faces_flat = self.faces.flatten()
        self.boundary_ids = wp.array(boundary_ids, dtype=int, device=self.device)

