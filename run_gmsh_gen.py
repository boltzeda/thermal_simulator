
import sys
import os
from pathlib import Path

# Add project root to path
current_dir = Path(__file__).resolve().parent
repo_root = current_dir.parent
sys.path.insert(0, str(repo_root))

from warp_thermal_solver.meshing import gmsh_generator

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", help="Path to geometry JSON", default=None)
    parser.add_argument("--output", help="Path to output .msh", default=None)
    args = parser.parse_args()

    # Input Geometry
    if args.json:
        json_path = Path(args.json).resolve()
    else:
        # Default logic
        json_path = repo_root.parent / "high_speed_components" / "pcb_geometry.json"
        
    if not json_path.exists():
         # Fallback if structure is different
         json_path = Path("../../high_speed_components/pcb_geometry.json").resolve()
    
    if not json_path.exists():
        print(f"Error: Geometry file not found: {json_path}")
        # Try one more location
        json_path = Path("/home/boltzmann6/chip_design/chip_design/high_speed_components/pcb_geometry.json")
    
    output_dir = current_dir / "thermal_output"
    output_dir.mkdir(exist_ok=True)
    
    if args.output:
        mesh_path = Path(args.output).resolve()
    else:
        mesh_path = output_dir / "pcb_thermal.msh"
    
    print(f"Generating mesh from {json_path}...")
    print(f"Output: {mesh_path}")
    
    try:
        # gmsh_generator.run(geometry_file, output_mesh_path)
        gmsh_generator.run(str(json_path), str(mesh_path))
        print("Mesh generation successful.")
    except Exception as e:
        print(f"Mesh generation failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
