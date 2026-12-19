
"""
Pipeline Script to Prepare PCB Model for GPU Thermal Solver.
Step 1: Extract Geometry from KiCad -> pcb_geometry.json
Step 2: Generate Mesh from Geometry -> pcb_thermal.msh
Step 3: (Optional) Generate Template Configuration -> case.json

Usage:
    python prepare_pcb_model.py path/to/board.kicad_pcb
"""

import sys
import os
import argparse
import json
from pathlib import Path

# Fix path to ensure we can import warp_thermal_solver
current_dir = Path(__file__).resolve().parent
repo_root = current_dir.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from warp_thermal_solver.geometry import extract_kicad
from warp_thermal_solver.meshing import gmsh_generator

def main():
    parser = argparse.ArgumentParser(description="Prepare PCB Model for GPU Thermal Solver")
    parser.add_argument("pcb_file", help="Path to .kicad_pcb file")
    parser.add_argument("--output_dir", "-o", default="thermal_output", help="Output directory")
    parser.add_argument("--batch", action="store_true", help="Run in batch mode (no interactive prompts, defaults used)")
    parser.add_argument("--solver", choices=["cg", "cholesky"], default="cg", help="Linear solver to use in batch mode")
    parser.add_argument("--default_power", type=float, default=0.0, help="Default power (W) for components in batch mode")
    args = parser.parse_args()
    
    pcb_path = Path(args.pcb_file).resolve()
    if not pcb_path.exists():
        print(f"Error: PCB file not found: {pcb_path}")
        sys.exit(1)
        
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print(f"--- Preparing PCB Model ---")
    print(f"Input: {pcb_path}")
    print(f"Output: {output_dir}")
    
    # 1. Extract Geometry
    geom_file = output_dir / "pcb_geometry.json"
    print(f"\n[1/3] Extracting Geometry...")
    try:
        extract_kicad.run(str(pcb_path), str(geom_file))
    except Exception as e:
        print(f"Error extracting geometry: {e}")
        sys.exit(1)
        
    # 2. Generate Mesh
    mesh_file = output_dir / "pcb_thermal.msh"
    print(f"\n[2/3] Generating Mesh...")
    try:
        gmsh_generator.run(str(geom_file), str(mesh_file))
    except Exception as e:
        print(f"Error generating mesh: {e}")
        sys.exit(1)
        
    # 3. Generate SIF-like Config
    print(f"\n[3/3] Generating Configuration...")
    config_file = output_dir / "case.json"
    
    # SIF-like JSON Structure (mirrors ElmerFEM .sif exactly)
    config = {
        "Header": {
            "mesh_file": str(mesh_file.name),
            "results_directory": str(output_dir)
        },
        "Simulation": {
            "type": "steady_state",
            "max_iterations": 1,
            "output_file": "results.vtu",
            "linear_solver": "cg"
        },
        "Constants": {
            "stefan_boltzmann": 5.67e-08,
            "ambient_temperature": 298.15
        },
        "Materials": {
            "1": {
                "name": "FR4",
                "heat_conductivity": 0.25,
                "density": 1850.0,
                "heat_capacity": 1100.0
            },
            "2": {
                "name": "Copper",
                "heat_conductivity": 400.0,
                "density": 8960.0,
                "heat_capacity": 385.0
            },
            "3": {
                "name": "Silicon",
                "heat_conductivity": 150.0,
                "density": 2330.0,
                "heat_capacity": 700.0
            }
        },
        "Bodies": {
            "1": {
                "name": "FR4_Substrate",
                "target_bodies": [1],
                "equation": 1,
                "material": 1
            },
            "2": {
                "name": "Copper_Layers",
                "target_bodies": [2],
                "equation": 1,
                "material": 2
            }
        },
        "BodyForces": {},
        "Equations": {
            "1": {
                "name": "Heat Equation",
                "active_solvers": [1]
            }
        },
        "Solvers": {
            "1": {
                "equation": "Heat Equation",
                "variable": "Temperature",
                "linear_system_solver": "iterative",
                "linear_system_method": "cg",
                "linear_system_max_iterations": 2000,
                "linear_system_tolerance": 1.0e-8,
                "linear_system_preconditioning": "jacobi"
            }
        },
        "Boundaries": {
            "101": {
                "name": "External_Surfaces",
                "target_boundaries": [101],
                "heat_transfer_coefficient": 10.0,
                "external_temperature": 298.15
            }
        },
        "InitialConditions": {
            "1": {
                "name": "Room Temperature",
                "temperature": 298.15
            }
        }
    }
    
    # Auto-detect components from geometry
    with open(geom_file, 'r') as f:
        geom_data = json.load(f)
        
    base_comp_id = 3
    components = geom_data.get("components", [])
    
    print(f"Found {len(components)} components.")
    if not args.batch:
        print("Please enter heat source power (Watts) for each.")
        print("Press Enter to skip (default 0.0 W).\n")
    
    for i, comp in enumerate(components):
        body_id = base_comp_id + i
        ref = comp["ref"]
        
        power = args.default_power
        if not args.batch:
            # Interactive Input
            user_input = input(f"  > Power for {ref} ({comp['type']}): ").strip()
            if user_input:
                try:
                    power = float(user_input)
                except ValueError:
                    print(f"    Invalid number, using 0.0 W")
        else:
             print(f"  - {ref}: {power} W (Batch Default)")
        
        # Calculate volumetric heat source (W/m^3)
        comp_volume = comp["width"] * comp["height"] * 1.0 * 1e-9  # mm^3 to m^3
        q_vol = power / comp_volume if comp_volume > 0 else 0.0
                
        # Add Body entry (matching SIF Body N syntax)
        config["Bodies"][str(body_id)] = {
            "name": f"Component_{ref}",
            "target_bodies": [body_id],
            "equation": 1,
            "material": 3,
            "body_force": i + 1
        }
        
        # Add BodyForce entry (matching SIF Body Force N syntax)
        config["BodyForces"][str(i + 1)] = {
            "name": f"Source_{ref}",
            "heat_source": q_vol,
            "power_watts": power
        }
    
    # Solver Selection
    solver_method = "cg"
    if args.batch:
        solver_method = args.solver
    else:
        print("\nSelect Linear Solver:")
        print("  [1] Iterative (Conjugate Gradient) - Recommended for large meshes")
        print("  [2] Direct (Cholesky) - Faster for small meshes, memory intensive")
        solver_choice = input("  > Choice [1]: ").strip()
        
        if solver_choice == "2":
            solver_method = "cholesky"
            
    if solver_method == "cholesky":
        config["Simulation"]["linear_solver"] = "cholesky"
        config["Solvers"]["1"]["linear_system_solver"] = "direct"
        config["Solvers"]["1"]["linear_system_method"] = "cholesky"
    else:
        config["Simulation"]["linear_solver"] = "cg"
        
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
        
    print(f"\nConfiguration saved to: {config_file}")
    print(f"Selected Solver: {config['Simulation']['linear_solver']}")
    print("\n--- Done ---")
    print(f"Next Steps:")
    print(f"1. Run solver: python -m warp_thermal_solver.fem.run_solver {config_file}")

if __name__ == "__main__":
    main()
