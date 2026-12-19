
import json
import os
import sys
from pathlib import Path

# Fix paths
current_dir = Path.cwd()
# We assume running from warp_thermal_solver directory or handled by caller

def main():
    # Paths
    script_dir = Path(__file__).resolve().parent
    
    # Input Geometry
    # Finding relative to script: ../high_speed_components/pcb_geometry.json
    json_path = script_dir.parent / "high_speed_components" / "pcb_geometry.json"
    if not json_path.exists():
         # Fallback to absolute if simple relative fails (e.g. symlinks)
         json_path = Path("/home/boltzmann6/chip_design/chip_design/high_speed_components/pcb_geometry.json")
    
    if not json_path.exists():
        print(f"Error: {json_path} not found.")
        sys.exit(1)
        
    # Mesh File (already generated)
    mesh_path = script_dir / "thermal_output" / "pcb_thermal.msh"
    if not mesh_path.exists():
        print(f"Error: {mesh_path} not found. Run mesh generator first.")
        sys.exit(1)
        
    output_dir = script_dir / "thermal_output"
    output_dir.mkdir(exist_ok=True)
    
    config_file = output_dir / "case.json"
    
    # Load geometry to find components
    with open(json_path, 'r') as f:
        geom_data = json.load(f)
    
    components = geom_data.get("components", [])
    
    # Power Map (from high_speed_components/setup_elmer_sim.py)
    power_map = {
        "Q1": 0.05,
        "R2": 0.15,
        "R1": 0.002,
        "J1": 0.01,
        "J2": 0.01,
        "J3": 0.01,
    }
    
    # Construct Config
    config = {
        "Header": {
            "mesh_file": str(mesh_path),
            "results_directory": str(output_dir),
            "mesh_scale": 0.001
        },
        "Simulation": {
            "type": "steady_state",
            "linear_solver": "direct",
            "Post File": "results.vtu" 
        },
        "Constants": {
            "ambient_temperature": 298.15
        },
        "Materials": {
            "1": {"name": "FR4", "heat_conductivity": 0.25},
            "2": {"name": "Copper", "heat_conductivity": 400.0},
            "3": {"name": "Silicon", "heat_conductivity": 150.0}
        },
        "Bodies": {
            "1": {"name": "FR4_Substrate", "target_bodies": [1], "material": 1},
            "2": {"name": "Copper_Layers", "target_bodies": [2], "material": 2}
        },
        "BodyForces": {},
        "Boundaries": {
            "101": {
                "name": "External_Surfaces",
                "heat_transfer_coefficient": 10.0,
                "external_temperature": 298.15
            }
        }
    }
    
    # Add Components
    base_comp_id = 3
    for i, comp in enumerate(components):
        ref = comp["ref"]
        body_id = base_comp_id + i
        phys_id = body_id # In gmsh generator, physical ID matches this sequence usually (or check logic)
        # In gmsh_generator.py: group_id = base_comp_id + i. Correct.
        
        # Calculate Power Density
        # volume = w * h * 1.0 (mm^3) -> convert to m^3
        # 1 mm^3 = 1e-9 m^3
        vol_m3 = (comp["width"] * comp["height"] * 1.0) * 1e-9
        
        power = power_map.get(ref, 0.0)
        q_vol = power / vol_m3 if vol_m3 > 0 else 0.0
        
        # Add Body
        config["Bodies"][str(body_id)] = {
            "name": f"Component_{ref}",
            "target_bodies": [phys_id],
            "material": 3,
            "body_force": i + 1
        }
        
        # Add Source
        if power > 0:
            config["BodyForces"][str(i + 1)] = {
                "name": f"Source_{ref}",
                "heat_source": q_vol
            }
            print(f"Component {ref}: {power}W -> {q_vol:.2e} W/m^3")
            
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
        
    print(f"Generated {config_file}")

if __name__ == "__main__":
    main()
