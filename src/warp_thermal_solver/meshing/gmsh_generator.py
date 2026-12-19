
"""
Gmsh Model Generator for PCB Thermal Simulation.
Generates 3D tetrahedral mesh from extracted geometry JSON.
"""

import json
import gmsh
from pathlib import Path

def load_geometry_data(json_file):
    with open(json_file, 'r') as f:
        return json.load(f)

def create_pcb_model(geometry_data, output_dir):
    gmsh.initialize()
    gmsh.model.add("pcb_thermal")
    
    factory = gmsh.model.occ
    
    stackup = geometry_data["stackup"]
    outline = geometry_data["outline"]
    components = geometry_data["components"]
    
    board_width = outline["width"]
    board_height = outline["height"]
    # Store original KiCad origin for component coordinate transformation
    kicad_origin_x = outline["min_x"]
    kicad_origin_y = outline["min_y"]
    
    # Normalize: place board at (0, 0) in mesh coordinates
    mesh_origin_x = 0.0
    mesh_origin_y = 0.0
    
    print(f"Board: {board_width:.2f} x {board_height:.2f} mm")
    print(f"KiCad Origin: ({kicad_origin_x:.2f}, {kicad_origin_y:.2f})")
    print(f"Mesh Origin: ({mesh_origin_x:.2f}, {mesh_origin_y:.2f})")
    
    # 1. Create Layers - placed at (0, 0) in mesh space
    layer_volumes = []
    for layer in stackup:
        z_bottom = layer["z_bottom"]
        thickness = layer["thickness"]
        layer_name = layer["name"]
        
        vol = factory.addBox(mesh_origin_x, mesh_origin_y, z_bottom, 
                              board_width, board_height, thickness)
        layer_volumes.append({
            "tag": vol,
            "name": layer_name,
            "type": layer["type"],
            "z_bottom": z_bottom,
            "thickness": thickness
        })
        print(f"Created layer: {layer_name}")
        
    # 2. Create Components - transform from KiCad absolute coords to mesh coords
    component_volumes = []
    pcb_top_z = stackup[-1]["z_top"] if stackup else 0
    component_height = 1.0 # Default
    
    for comp in components:
        # Component center in KiCad absolute coordinates
        cx = comp["x"]
        cy = comp["y"]
        half_w = comp["width"] / 2
        half_h = comp["height"] / 2

        # Transform from KiCad coordinates to mesh coordinates:
        # In KiCad, (cx, cy) is absolute. We need to place it relative to the board origin.
        # mesh_x = (cx - kicad_origin_x) - half_w  (to get bottom-left corner)
        # mesh_y = (cy - kicad_origin_y) - half_h  (same, no Y flip needed for this board)
        x = (cx - kicad_origin_x) - half_w
        y = (cy - kicad_origin_y) - half_h
        
        # Clamp to board bounds (0 to board_width/height)
        x = max(0, min(x, board_width - comp["width"]))
        y = max(0, min(y, board_height - comp["height"]))
        
        vol = factory.addBox(x, y, pcb_top_z, 
                              comp["width"], comp["height"], component_height)
        component_volumes.append({
            "tag": vol,
            "ref": comp["ref"],
            "type": comp["type"]
        })
        print(f"Created component: {comp['ref']} at ({x:.2f}, {y:.2f})")
        
    factory.synchronize()
    
    # 3. Boolean Fragments
    input_volumes = [(3, lv["tag"]) for lv in layer_volumes] + [(3, cv["tag"]) for cv in component_volumes]
    result = factory.fragment(input_volumes, [])
    factory.synchronize()
    
    output_tags = result[0]
    output_map = result[1]
    
    # 4. Physical Groups
    final_component_tags = {}
    all_component_volumes = set()
    
    num_layers = len(layer_volumes)
    for i, cv in enumerate(component_volumes):
        idx = num_layers + i
        fragments = [tag for dim, tag in output_map[idx]]
        final_component_tags[cv["ref"]] = fragments
        all_component_volumes.update(fragments)
        
    final_fr4_tags = []
    final_copper_tags = []
    
    for i, lv in enumerate(layer_volumes):
        fragments = [tag for dim, tag in output_map[i]]
        layer_only = [t for t in fragments if t not in all_component_volumes]
        if lv["type"] == "Dielectric":
            final_fr4_tags.extend(layer_only)
        else:
            final_copper_tags.extend(layer_only)

    if final_fr4_tags:
        gmsh.model.addPhysicalGroup(3, final_fr4_tags, 1)
        gmsh.model.setPhysicalName(3, 1, "FR4_Substrate")
        
    if final_copper_tags:
        gmsh.model.addPhysicalGroup(3, final_copper_tags, 2)
        gmsh.model.setPhysicalName(3, 2, "Copper_Layers")
        
    base_comp_id = 3
    for i, (ref, tags) in enumerate(final_component_tags.items()):
        if tags:
            group_id = base_comp_id + i
            gmsh.model.addPhysicalGroup(3, tags, group_id)
            gmsh.model.setPhysicalName(3, group_id, f"Component_{ref}")
            
    # 5. Boundaries (Surface 101)
    all_surfaces = gmsh.model.getEntities(2)
    external_surfaces = []
    for dim, tag in all_surfaces:
        upward, _ = gmsh.model.getAdjacencies(2, tag)
        if len(upward) == 1:
            external_surfaces.append(tag)
            
    if external_surfaces:
        gmsh.model.addPhysicalGroup(2, external_surfaces, 101)
        gmsh.model.setPhysicalName(2, 101, "External_Surfaces")
        
    # 6. Mesh Generation
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.1)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 1.0)
    gmsh.option.setNumber("Mesh.Algorithm", 6) # Frontal-Delaunay for 2D
    gmsh.option.setNumber("Mesh.Algorithm3D", 10) # HXT
    gmsh.option.setNumber("General.NumThreads", 16) # Use 16 cores (Correct Option)
    
    gmsh.model.mesh.generate(3)
    
    mesh_file = output_dir / "pcb_thermal.msh"
    gmsh.write(str(mesh_file))
    gmsh.finalize()
    
    return mesh_file

def run(geometry_file, output_mesh_path):
    geometry_data = load_geometry_data(geometry_file)
    output_mesh_path = Path(output_mesh_path)
    output_dir = output_mesh_path.parent
    output_dir.mkdir(exist_ok=True, parents=True) # Ensure dir exists
    
    # create_pcb_model calculates mesh file path internally based on output_dir
    # But arguments say output_mesh_path. Steps must adapt.
    # The original script `create_pcb_model` takes output_dir and writes "pcb_thermal.msh" there.
    # We should respect output_mesh_path.
    
    # We'll temporarily modify create_pcb_model to accept the full path, OR rename valid file.
    # Let's modify create_pcb_model slightly in this copy to be more flexible.
    # Actually, to be "same", I should keep it close. 
    # But for pipeline to work, it expects a file.
    
    # I modified the code above to: `mesh_file = output_dir / "pcb_thermal.msh"`
    # But wait, run() passes output_mesh_path.
    # If the user wants EXACT same script, I should stick to original signatures?
    # Original: create_pcb_model(geometry_data, output_dir)
    # Pipeline: calls run(geom_file, output_mesh)
    
    # I will stick to original logic: output_dir.
    # But rename result if needed?
    # Simple fix: Let's make `create_pcb_model` take specific file path if I edited it.
    # I edited `create_pcb_model` above? 
    # Yes: `mesh_file = output_dir / "pcb_thermal.msh"`
    # I will stick to that to be "same" as original logic.
    
    # Just ensure `run` handles it.
    generated = create_pcb_model(geometry_data, output_dir)
    # If output_mesh_path is different name, rename it.
    if generated != output_mesh_path:
        import shutil
        shutil.move(generated, output_mesh_path)
