
"""
Simulation Loader.
Bridge between Parsed Configuration (Dict) and FEMHeatSolver.
"""

import os
import meshio
import numpy as np
from .mesh import FEMMesh
from .heat_solver import FEMHeatSolver

class SimulationLoader:
    def __init__(self, config, base_dir="."):
        self.config = config
        self.base_dir = base_dir
        self.solver = None
        self.mesh = None
        
    def load(self):
        """Main entry point to build the solver"""
        
        # 1. Load Mesh
        # Try to find mesh file in Simulation section
        mesh_file = self._get_mesh_file()
        if not mesh_file:
            print(f"Warning: No Mesh file specified. checking current dir...")
            candidates = [f for f in os.listdir(self.base_dir) if f.endswith(".msh")]
            if candidates:
                mesh_file = os.path.join(self.base_dir, candidates[0])
            else:
                 raise ValueError("No Mesh file specified or found.")
            
        print(f"Loading mesh from: {mesh_file}")
        self._load_mesh(mesh_file)
        
        # 2. Initialize Solver
        self.solver = FEMHeatSolver(self.mesh)
        
        # 3. Load Materials
        self._load_materials()
        
        # 4. Load Bodies (Map Materials to Elements and Prepare Force Map)
        # Store force_map: body_force_id -> list of element indices
        self.body_force_map = {} 
        self._load_bodies()
        
        # 5. Load Body Forces (Heat Sources)
        self._load_heat_sources()
        
        # 6. Load Boundaries (Convection)
        self._load_boundaries()
        
        return self.solver

    def _load_materials(self):
        mats = self.config.get("Materials", {})
        # Handle list vs dict
        items = []
        if isinstance(mats, dict):
            for k, v in mats.items():
                v['id'] = k
                items.append(v)
        else:
            items = mats
            
        for data in items:
            name = data.get("name", f"Mat_{data.get('id')}")
            # Try diverse naming for conductivity
            k = data.get("heat_conductivity") or data.get("Heat Conductivity")
            if k is None: continue
            
            self.solver.add_material(name, float(k))
            
    def _load_bodies(self):
        bodies = self.config.get("Bodies", {})
        items = []
        if isinstance(bodies, dict):
            for k, v in bodies.items():
                v['id'] = k
                items.append(v)
        else:
            items = bodies
            
        for data in items:
            # 1. Get Elements
            target_bodies = data.get("target_bodies") # List of Physical IDs
            if not target_bodies: continue
            
            element_indices = []
            for phys_id in target_bodies:
                if phys_id in self.mesh.physical_groups:
                    # physical_groups[id] is a Warp array. Convert to numpy for list concat (inefficient but safe)
                    inds = self.mesh.physical_groups[phys_id].numpy().tolist()
                    element_indices.extend(inds)
            
            if not element_indices: continue
            
            # 2. Assign Material through Solver
            mat_id = str(data.get("material")) # ID reference
            # Find material Name from ID? 
            # Loader logic flaw: Solver works by Name. Config gives ID.
            # Need lookup. self._load_materials should have stored name mapping?
            # Re-read Config for Mat Name
            mat_config = self.config.get("Materials", {}).get(mat_id, {})
            mat_name = mat_config.get("name", f"Mat_{mat_id}")
            
            try:
                self.solver.set_element_material(element_indices, mat_name)
            except ValueError:
                print(f"Warning: Material {mat_name} not found for Body {data.get('name')}")
            
            # 3. Map Body Force
            bf_id = data.get("body_force")
            if bf_id is not None:
                bf_id_str = str(bf_id)
                if bf_id_str not in self.body_force_map:
                    self.body_force_map[bf_id_str] = []
                self.body_force_map[bf_id_str].extend(element_indices)

    def _load_heat_sources(self):
        bfs = self.config.get("BodyForces", {})
        items = []
        if isinstance(bfs, dict):
            for k, v in bfs.items():
                v['id'] = k
                items.append(v)
        else:
            items = bfs
            
        for data in items:
            bf_id = str(data.get("id"))
            name = data.get("name", f"Source_{bf_id}")
            
            # Heat Source Q (W/m3)
            # Check keywords
            q = data.get("heat_source") or data.get("Heat Source")
            
            if q is None: continue
            q = float(q)
            
            # Register with Solver
            source_handle = self.solver.add_heat_source(name, q)
            
            # Apply to Elements
            if bf_id in self.body_force_map:
                indices = self.body_force_map[bf_id]
                self.solver.set_element_source(indices, source_handle)

    def _get_mesh_file(self):
        # SIF logic: Header > Mesh DB or explicit
        # For simplicity, we assume .msh file with same base name as case.sif or explicit
        # In Elmer SIF: "Post File = case.vtu" -> implied mesh? No.
        # "Mesh DB" usually points to directory.
        
        # Check Simulation > Post File
        sim_sec = self.config.get("Simulation", {})
        post_file = sim_sec.get("Post File", "")
        if post_file:
            # If "case.vtu", maybe mesh is "case.msh" or provided externally?
            # We will look for a "mesh_file" key in generic config, or infer.
            pass
            
        # JSON logic might have "mesh": "file.msh"
        if "mesh" in self.config:
            return os.path.join(self.base_dir, self.config["mesh"])
            
        # Fallback: Look for any .msh in base_dir
        # Logic: If user ran "python run.py case.sif", maybe "pcb_thermal.msh" is there.
        # This is weak. Let's require it or infer from "Mesh DB".
        
        header = self.config.get("Header", {})
        mesh_db = header.get("Mesh DB", "") 
        # mesh_db format: "path" "meshname"
        if isinstance(mesh_db, list) and len(mesh_db) >= 2:
             # ElmerGrid folder structure?
             pass
             
        # Hardcoded fallback for this specific project structure if fail
        candidates = [f for f in os.listdir(self.base_dir) if f.endswith(".msh")]
        if len(candidates) == 1:
            return os.path.join(self.base_dir, candidates[0])
            
        return None

    def _load_mesh(self, filepath):
        mesh_data = meshio.read(filepath)
        nodes = mesh_data.points
        
        # Check for scaling factor in Header or Simulation
        # Header priority
        header = self.config.get("Header", {})
        scale = header.get("mesh_scale")
        
        if scale is None:
             sim_sec = self.config.get("Simulation", {})
             scale = sim_sec.get("mesh_scale") # Fallback
             
        if scale is not None:
             scale = float(scale)
             print(f"Scaling mesh coordinates by {scale}")
             nodes = nodes * scale

        # Aggregate all tetra blocks
        all_elements = []
        all_phys_ids = []
        
        # meshio separates blocks. We need to iterate and collect.
        
        for block in mesh_data.cells:
            if block.type == "tetra":
                all_elements.append(block.data)
                
        if not all_elements:
            raise ValueError(f"No tetrahedrons found in {filepath}")
            
        elements = np.vstack(all_elements)
        self.mesh = FEMMesh(nodes, elements, element_type="tet4")
        
        # Load Volume Physical Groups
        # Need to align with the aggregated elements.
        # meshio cell_data_dict['gmsh:physical']['tetra'] is usually a single concatenated array matching the sum of tetra blocks?
        # Let's verify. Usually yes.
        # But if there are multiple tetra blocks, does cell_data also break down?
        # In current meshio, yes, cell_data is dict of list of arrays, OR dict of array.
        # If cells is list of blocks, cell_data usually matches list of blocks.
        # But 'gmsh:physical' special handling might flatten it.
        # Let's try to assume it matches structure or is flat.
        
        # Robust approach: check length.
        phys_data = None
        if 'gmsh:physical' in mesh_data.cell_data_dict:
             phys_data = mesh_data.cell_data_dict['gmsh:physical']
        
        # If phys_data is available, it should map to the blocks.
        # If 'tetra' key gives an array, check if it matches total length.
        
        if phys_data and 'tetra' in phys_data:
            p_data = phys_data['tetra']
            # p_data might be list of arrays or one array
            if isinstance(p_data, list):
                # Concatenate
                phys_ids = np.concatenate(p_data)
            else:
                phys_ids = p_data
                
            # Verify length
            if len(phys_ids) == len(elements):
                # We have a 1-to-1 map. Valid.
                unique_ids = np.unique(phys_ids)
                for pid in unique_ids:
                    indices = np.where(phys_ids == pid)[0]
                    self.mesh.add_physical_group(int(pid), indices)
            else:
                print(f"Warning: Physical ID count {len(phys_ids)} mismatch Element count {len(elements)}")
        else:
             print("Warning: No 'gmsh:physical' data for tetras.")

        # Load Boundary (Surface) Mesh
        # Aggregate all triangle blocks
        all_faces = []
        all_boundary_ids = []
        
        if 'gmsh:physical' in mesh_data.cell_data_dict and 'triangle' in mesh_data.cell_data_dict['gmsh:physical']:
             # meshio usually concatenates data if it concatenates cells? 
             # No, meshio separates blocks. We need to match blocks to cell_data.
             # This is complex in generic meshio.
             # BUT 'gmsh:physical' dictionary usually has one array per cell type that represents the concatenation of all blocks of that type?
             # Let's verify meshio behavior:
             # cell_data_dict['gmsh:physical']['triangle'] is typically a single array matching the sum of all 'triangle' cells.
             pass
             
        # Simpler approach: Iterate blocks, collect faces.
        # Check corresponding physical IDs from the matching block index in cell_data if available.
        # Note: meshio structure varies by version.
        # Safe way: Iterate mesh_data.cells loop again.
        
        # We need to construct a single Face array for Warp
        triangle_counts = []
        for block in mesh_data.cells:
            if block.type == "triangle":
                all_faces.append(block.data)
                triangle_counts.append(len(block.data))
        
        if all_faces:
             faces = np.vstack(all_faces)
             
             # Now for Physical IDs
             # meshio.cell_data_dict['gmsh:physical']['triangle'] SHOULD match the vstack of faces
             if 'gmsh:physical' in mesh_data.cell_data_dict and 'triangle' in mesh_data.cell_data_dict['gmsh:physical']:
                 boundary_ids = mesh_data.cell_data_dict['gmsh:physical']['triangle']
                 print(f"Found Boundary Physical IDs: {np.unique(boundary_ids)}")
             else:
                 print("Warning: 'gmsh:physical' or 'triangle' data not found in mesh!")
                 print(f"Keys: {mesh_data.cell_data_dict.keys()}")
                 boundary_ids = np.zeros(len(faces), dtype=int)
             
             # Safety check
             if len(boundary_ids) != len(faces):
                 print(f"Warning: Triangle Physical IDs count ({len(boundary_ids)}) mismatch faces ({len(faces)}). using zeros.")
                 boundary_ids = np.zeros(len(faces), dtype=int)
                 
             self.mesh.set_boundary_mesh(faces, boundary_ids)
             print(f"Loaded Surface Mesh: {len(faces)} triangles (aggregated)")

    def _load_boundaries(self):
        # Load Boundaries Convection Params
        bcs = self.config.get("Boundaries", {})
        # JSON format list of dicts or SIF dict of dicts (1: {...})
        
        # Iterate safely
        items = []
        if isinstance(bcs, list): # JSON config style?
            items = bcs # List of dicts checks
        elif isinstance(bcs, dict): # SIF style
            items = []
            for k, v in bcs.items():
                v['id'] = k # Inject ID from key if needed
                items.append(v)
                
        for data in items:
            # ID: Physical Group ID
            bid = data.get("id")
            if bid is None: continue
            
            # Check for Heat Transfer Coefficient
            if "heat_transfer_coefficient" in data:
                h = data.get("heat_transfer_coefficient")
            elif "Heat Transfer Coefficient" in data:
                h = data.get("Heat Transfer Coefficient")
            else:
                continue # No convection
                
            # Check for External Temperature
            if "external_temperature" in data:
                t_ext = data.get("external_temperature")
            elif "External Temperature" in data:
                t_ext = data.get("External Temperature")
            else:
                t_ext = 293.15 # Default 20C
                
            self.solver.add_convection(int(bid), float(h), float(t_ext))
