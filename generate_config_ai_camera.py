import json
import os
import sys
from pathlib import Path

def main():
    # Paths
    script_dir = Path(__file__).resolve().parent
    base_dir = script_dir.parent 
    
    # Input Geometry
    # Support Parallel Pipeline naming
    json_path = script_dir / "ai_camera_geometry.json"
    if not json_path.exists():
         json_path = script_dir / "pcb_geometry_ai_camera.json"
         
    if not json_path.exists():
         print(f"Error: {json_path} not found.")
         sys.exit(1)
        
    # Mesh File
    output_dir = script_dir / "thermal_output"
    output_dir.mkdir(exist_ok=True)
    mesh_path = output_dir / "ai_camera.msh"
    
    if not mesh_path.exists():
        print(f"Error: {mesh_path} not found. Run mesh generator first.")
        sys.exit(1)
        
    config_file = output_dir / "case_ai_camera.json"
    
    # Load geometry to find components
    with open(json_path, 'r') as f:
        geom_data = json.load(f)
    
    components = geom_data.get("components", [])
    
    # Power Map for AI Camera
    power_map = {
        "U11": 1.0,   # ESP32-S3 (WiFi/BT Active)
        "U13": 0.05,  # Optical Sensor/Chip
        "D9": 0.02,   # LED
        "D10": 0.02,
        "D11": 0.02,
        "D4": 0.02,
        "D6": 0.02,
        "D15": 0.02,
        "R25": 0.01,  # Resistor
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
            "linear_solver": "cg", # GPU Iterative (Dense Cholesky will OOM on 500k nodes)
            "Post File": "results_ai_camera.vtu"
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
        # In gmsh generator, physical ID matches this sequence usually (or check logic)
        # Using same logic as run_gmsh_gen.py
        phys_id = base_comp_id + i 
        
        # Calculate Power Density
        # volume = w * h * 1.0 (mm^3) -> convert to m^3
        vol_m3 = (comp["width"] * comp["height"] * 1.0) * 1e-9
        
        power = power_map.get(ref, 0.0)
        q_vol = power / vol_m3 if vol_m3 > 0 else 0.0
        
        # Add Body
        # Note: bodies dict keys are typically strings of int IDs
        # BUT Warp loader keys on body_id.
        # Let's map logical body ID (unique) to physical IDs
        
        # We need a unique body tag for Warp config. The key in "Bodies" is arbitrary but unique.
        # But target_bodies MUST match mesh physical IDs.
        
        config["Bodies"][str(phys_id)] = {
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
