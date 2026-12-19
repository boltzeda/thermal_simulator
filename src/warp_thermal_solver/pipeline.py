"""
Unified Thermal Simulation Pipeline.

Automates the entire workflow from KiCad PCB input to thermal results output.

Usage:
    python run_thermal_pipeline.py <pcb_file.kicad_pcb> --power_map <power_map.json> [--ambient_t <temperature_K>]
    
    Or interactively:
    python run_thermal_pipeline.py <pcb_file.kicad_pcb>
"""

import os
import sys
import json
import argparse
import time
import subprocess
from pathlib import Path

from warp_thermal_solver.geometry.generate_gerbers import generate_gerbers
from warp_thermal_solver.geometry.extract_kicad import run_with_gerber_gen, generate_component_list
from warp_thermal_solver.meshing.gmsh_generator import create_pcb_model, load_geometry_data
from warp_thermal_solver.materials import (
    THERMAL_CONDUCTIVITY,
    CONVECTION_COEFFICIENT,
    DEFAULT_AMBIENT_TEMPERATURE,
    get_conductivity
)

# =============================================================================
# CONFIGURATION
# =============================================================================
MESH_THRESHOLD = 1550000  # Elements: Below this, use Direct solver


def get_mesh_element_count(mesh_file: Path) -> int:
    """Read mesh file and return number of elements."""
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.open(str(mesh_file))
    
    # Get all element types
    elem_types, elem_tags, _ = gmsh.model.mesh.getElements()
    total_elements = sum(len(tags) for tags in elem_tags)
    
    gmsh.finalize()
    return total_elements


def generate_config(geometry_data: dict, mesh_file: Path, power_map: dict, 
                    ambient_t: float, output_dir: Path, 
                    solver_method="auto", output_filename="results.vtu") -> Path:
    """Generate simulation configuration JSON compatible with sim_loader."""
    
    # Constants from gmsh_generator
    ID_FR4 = 1
    ID_COPPER = 2
    ID_COMP_BASE = 3
    ID_SURFACE = 101 # External Surface
    
    # 1. Materials
    # We define standard materials matching the Physical Groups aggregation
    # Note: sim_loader requires "heat_conductivity" key
    materials = {
        "FR4": {"name": "FR4", "heat_conductivity": 0.3},
        "Copper": {"name": "Copper", "heat_conductivity": 398.0},
        "Silicon": {"name": "Silicon", "heat_conductivity": 148.0}, # Default for components
        "Air": {"name": "Air", "heat_conductivity": 0.026}
    }
    
    # 2. Bodies (Map Physical Groups to Materials and Forces)
    bodies = []
    body_forces = []
    
    # FR4 Substrate (Physical ID 1)
    bodies.append({
        "name": "FR4 Layers",
        "target_bodies": [ID_FR4],
        "material": "FR4"
    })
    
    # Copper Layers (Physical ID 2)
    bodies.append({
        "name": "Copper Layers",
        "target_bodies": [ID_COPPER],
        "material": "Copper"
    })
    
    # Components (ID 3 + index)
    components = geometry_data.get("components", [])
    
    for i, comp in enumerate(components):
        phys_id = ID_COMP_BASE + i
        ref = comp["ref"]
        
        body_entry = {
            "name": f"Component {ref}",
            "target_bodies": [phys_id],
            "material": "Silicon"
        }
        
        # Power -> Body Force (W/m3)
        # Power Map uses 'ref'
        power = power_map.get(ref, 0.0)
        
        if power > 0:
            # Calculate Volume (assuming 1mm thickness from gmsh_generator)
            # Units: mm -> m
            w_m = comp["width"] * 1e-3
            h_m = comp["height"] * 1e-3
            t_m = 1.0 * 1e-3 
            vol_m3 = w_m * h_m * t_m
            
            if vol_m3 > 0:
                q = power / vol_m3
                
                bf_id = len(body_forces) + 1
                body_forces.append({
                    "id": bf_id,
                    "name": f"Source_{ref}",
                    "heat_source": q
                })
                
                body_entry["body_force"] = bf_id
            
        bodies.append(body_entry)
        
    # 3. Boundaries
    boundaries = [
        {
            "id": ID_SURFACE,
            "heat_transfer_coefficient": CONVECTION_COEFFICIENT,
            "external_temperature": ambient_t
        }
    ]

    config = {
        "Simulation": {
            "mesh": str(Path(mesh_file).resolve()),
            "Post File": str((Path(output_dir) / output_filename).resolve()),
            "linear_solver": solver_method,
            "mesh_scale": 0.001  # Convert mm to m
        },
        "Materials": materials,
        "Bodies": bodies,
        "BodyForces": body_forces,
        "Boundaries": boundaries
    }
    
    config_filename = f"case_{solver_method}.json" if solver_method != "auto" else "case.json"
    config_file = output_dir / config_filename
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"Configuration saved: {config_file}")
    return config_file


def run_solver(config_file: Path, method: str) -> dict:
    """Run the thermal solver with specified method."""
    # from warp_thermal_solver.fem.run_solver import main as solver_main (Moved to subprocess)
    
    # Modify config to set method
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    config["Simulation"]["linear_solver"] = method
    
    # Update output filename to include method
    original_output = Path(config["Simulation"]["Post File"])
    method_output = original_output.parent / f"results_{method}.vtu"
    config["Simulation"]["Post File"] = str(method_output)
    
    # Write temporary config
    temp_config = config_file.parent / f"case_{method}.json"
    with open(temp_config, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Running Solver: {method.upper()}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    # Run solver in subprocess to ensure memory is released
    # We run from the project root (parent of warp_thermal_solver)
    project_root = Path(__file__).parent.parent
    
    cmd = [
        sys.executable,
        "-m",
        "warp_thermal_solver.fem.run_solver",
        str(temp_config.resolve())  # Use absolute path
    ]
    
    try:
        # Run with project root as cwd to ensure imports work
        result = subprocess.run(
            cmd,
            cwd=str(project_root),
            check=True,
            capture_output=False  # Let stdout/stderr flow to console
        )
        success = True
        residual = 0.0  # Would need to parse from solver output for real comparison
    except subprocess.CalledProcessError as e:
        print(f"Solver {method} failed with exit code {e.returncode}")
        success = False
        residual = float('inf')
    except Exception as e:
        print(f"Solver {method} failed to launch: {e}")
        success = False
        residual = float('inf')
    
    elapsed = time.time() - start_time
    
    return {
        "method": method,
        "success": success,
        "output_file": str(method_output),
        "elapsed_time": elapsed,
        "residual": residual
    }


def select_best_result(results: list) -> str:
    """Select the best result from multiple solver runs."""
    successful = [r for r in results if r["success"]]
    
    if not successful:
        raise RuntimeError("All solvers failed!")
    
    if len(successful) == 1:
        return successful[0]["output_file"]
    
    # Compare by residual (lower is better)
    best = min(successful, key=lambda r: r["residual"])
    print(f"\nBest result: {best['method']} (residual: {best['residual']:.2e}, time: {best['elapsed_time']:.2f}s)")
    return best["output_file"]


def visualize_hotspots(results_vtu: str, output_dir: Path):
    """Generate hotspot visualization."""
    if os.environ.get("SKIP_VISUALIZATION", "0").lower() in ["1", "true", "yes"]:
        print("[INFO] Skipping visualization as requested by SKIP_VISUALIZATION env var.")
        return

    from warp_thermal_solver.visualization.visualize_hotspots import main as viz_main
    
    output_png = output_dir / "hotspot_map.png"
    sys.argv = ['visualize_hotspots', results_vtu, '-o', str(output_png)]
    
    try:
        viz_main()
        print(f"Hotspot map saved: {output_png}")
    except Exception as e:
        print(f"Visualization failed: {e}")

def run_extraction_phase(pcb_file: Path, output_dir: Path) -> dict:
    """
    Phase 1: Extract PCB data for frontend display.
    
    Generates gerbers, pcb_geometry.json, and component_list.json.
    The component_list.json can be sent to DB for frontend to display.
    
    Args:
        pcb_file: Path to .kicad_pcb file
        output_dir: Directory to save outputs
        
    Returns:
        Dictionary with paths to generated files:
        {
            "component_list": Path to component_list.json (for DB upload),
            "pcb_geometry": Path to pcb_geometry.json,
            "gerber_dir": Path to gerbers directory,
            "output_dir": Path to output directory
        }
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Output Directory: {output_dir}")
    
    # ==========================================================================
    # STEP 1: Generate Gerbers
    # ==========================================================================
    print("\n" + "="*60)
    print("STEP 1: Generating Gerber Files")
    print("="*60)
    
    gerber_dir = output_dir / "gerbers"
    generate_gerbers(pcb_file, gerber_dir)
    
    # ==========================================================================
    # STEP 2: Extract Geometry
    # ==========================================================================
    print("\n" + "="*60)
    print("STEP 2: Extracting PCB Geometry")
    print("="*60)
    
    geometry_file = output_dir / "pcb_geometry.json"
    geometry_data = run_with_gerber_gen(pcb_file, geometry_file, gerber_dir)
    
    # ==========================================================================
    # STEP 3: Generate Component List
    # ==========================================================================
    print("\n" + "="*60)
    print("STEP 3: Generating Component List")
    print("="*60)
    
    component_list_file = output_dir / "component_list.json"
    generate_component_list(geometry_file, component_list_file)
    
    # ==========================================================================
    # EXTRACTION COMPLETE
    # ==========================================================================
    print("\n" + "="*60)
    print("EXTRACTION PHASE COMPLETE")
    print("="*60)
    print(f"  Component List: {component_list_file}")
    print(f"  PCB Geometry: {geometry_file}")
    print(f"  Gerbers: {gerber_dir}")
    print(f"  Output Directory: {output_dir}")
    print("\nNext: Upload component_list.json to DB, wait for power_map.json")
    
    return {
        "component_list": str(component_list_file),
        "pcb_geometry": str(geometry_file),
        "gerber_dir": str(gerber_dir),
        "output_dir": str(output_dir)
    }


def run_simulation_phase(pcb_file: Path, power_map_file: Path, output_dir: Path, 
                         ambient_t: float = None) -> str:
    """
    Phase 2: Run thermal simulation after power_map.json is available.
    
    This function should be called after the user fills power values in frontend
    and power_map.json is downloaded to the output directory.
    
    Args:
        pcb_file: Path to .kicad_pcb file
        power_map_file: Path to power_map.json (downloaded from frontend)
        output_dir: Directory with extraction outputs (same as run_extraction_phase)
        ambient_t: Ambient temperature in Kelvin (default from materials.py)
        
    Returns:
        Path to the results VTU file
    """
    output_dir = Path(output_dir)
    pcb_file = Path(pcb_file)
    power_map_file = Path(power_map_file)
    
    if ambient_t is None:
        ambient_t = DEFAULT_AMBIENT_TEMPERATURE
    
    # Load power map
    with open(power_map_file, 'r') as f:
        power_map_data = json.load(f)
    
    # Handle ambient temperature in power map if present
    if "ambient_temperature" in power_map_data:
        try:
            ambient_t = float(power_map_data["ambient_temperature"])
            print(f"Using Ambient Temperature from power_map: {ambient_t} K")
            del power_map_data["ambient_temperature"]
        except ValueError:
            pass
    
    power_map = power_map_data
    
    # Load geometry data
    geometry_file = output_dir / "pcb_geometry.json"
    if not geometry_file.exists():
        raise FileNotFoundError(f"pcb_geometry.json not found in {output_dir}. Run extraction phase first.")
    
    with open(geometry_file, 'r') as f:
        geometry_data = json.load(f)
    
    print(f"Ambient Temperature: {ambient_t} K")
    print(f"Power Map: {len(power_map)} components with power values")
    
    # ==========================================================================
    # STEP 4: Generate Mesh
    # ==========================================================================
    print("\n" + "="*60)
    print("STEP 4: Generating FEM Mesh")
    print("="*60)
    
    mesh_file = output_dir / f"{pcb_file.stem}.msh"
    
    if mesh_file.exists() and mesh_file.stat().st_size > 0:
        print(f"Mesh file found ({mesh_file.stat().st_size/1e6:.1f} MB). Skipping generation.")
    else:
        create_pcb_model(geometry_data, output_dir)
        
        default_mesh = output_dir / "pcb_thermal.msh"
        if default_mesh.exists() and default_mesh != mesh_file:
            default_mesh.rename(mesh_file)
    
    n_elements = get_mesh_element_count(mesh_file)
    print(f"Mesh generated: {n_elements:,} elements")
    
    # ==========================================================================
    # STEP 5: Generate Config
    # ==========================================================================
    print("\n" + "="*60)
    print("STEP 5: Generating Simulation Configuration")
    print("="*60)
    
    config_file = generate_config(geometry_data, mesh_file, power_map, ambient_t, output_dir)
    
    # ==========================================================================
    # STEP 6: Competitive Solver Execution
    # ==========================================================================
    print("\n" + "="*60)
    print("STEP 6: Running Thermal Solvers")
    print("="*60)
    
    solvers_to_run = []
    if n_elements < MESH_THRESHOLD:
        print(f"Mesh size ({n_elements:,}) < threshold ({MESH_THRESHOLD:,}): Queueing DIRECT solver")
        solvers_to_run = ["direct"]
    else:
        print(f"Mesh size ({n_elements:,}) >= threshold ({MESH_THRESHOLD:,}): Queueing Iterative Solvers")
        solvers_to_run = ["cg", "bicgstab"]
        
    results = []
    for method in solvers_to_run:
        result = run_solver(config_file, method)
        results.append(result)
        
    try:
        results_vtu = select_best_result(results)
    except RuntimeError as e:
        print(f"Simulation failed: {e}")
        raise e
        
    if not results_vtu:
        print("Simulation failed to produce results.")
        raise RuntimeError("Simulation produced no results")
    
    # ==========================================================================
    # STEP 7: Visualization
    # ==========================================================================
    print("\n" + "="*60)
    print("STEP 7: Generating Hotspot Visualization")
    print("="*60)
    
    visualize_hotspots(results_vtu, output_dir)
    
    # ==========================================================================
    # SIMULATION COMPLETE
    # ==========================================================================
    print("\n" + "="*60)
    print("SIMULATION PHASE COMPLETE")
    print("="*60)
    print(f"  Results: {results_vtu}")
    print(f"  Hotspot Map: {output_dir / 'hotspot_map.png'}")
    print(f"  Output Directory: {output_dir}")
    
    return results_vtu


def run_full_pipeline(pcb_file: Path, power_map: dict, ambient_t: float, output_dir: Path) -> str:
    """
    Execute the full thermal simulation pipeline (both phases combined).
    
    This is for backward compatibility and standalone use.
    For the two-phase workflow (with DB/frontend), use:
      1. run_extraction_phase() -> send component_list.json to DB
      2. Wait for power_map.json from frontend
      3. run_simulation_phase() -> run simulation
    
    Args:
        pcb_file: Path to .kicad_pcb file
        power_map: Dictionary of {ref: watts}
        ambient_t: Ambient temperature in Kelvin
        output_dir: Directory to save outputs
        
    Returns:
        Path to the results VTU file
    """
    output_dir = Path(output_dir)
    
    # Run extraction phase
    extraction_result = run_extraction_phase(pcb_file, output_dir)
    
    # Save power map to file (simulate what frontend would do)
    power_map_file = output_dir / "power_map.json"
    with open(power_map_file, 'w') as f:
        json.dump(power_map, f, indent=2)
    
    # Run simulation phase
    results_vtu = run_simulation_phase(pcb_file, power_map_file, output_dir, ambient_t)
    
    return results_vtu


def main():
    parser = argparse.ArgumentParser(
        description="Unified Thermal Simulation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_thermal_pipeline.py board.kicad_pcb --power_map power.json
  python run_thermal_pipeline.py board.kicad_pcb --power_map power.json --ambient_t 358.15
        """
    )
    parser.add_argument("pcb_file", help="Path to .kicad_pcb file")
    parser.add_argument("--power_map", "-p", help="Path to power map JSON file")
    parser.add_argument("--ambient_t", "-t", type=float, default=None,
                        help=f"Ambient temperature in Kelvin (default: {DEFAULT_AMBIENT_TEMPERATURE}K)")
    parser.add_argument("--output_dir", "-o", help="Output directory (default: thermal_output/)")
    args = parser.parse_args()
    
    pcb_file = Path(args.pcb_file).resolve()
    if not pcb_file.exists():
        print(f"Error: PCB file not found: {pcb_file}")
        sys.exit(1)
    
    # Setup output directory
    base_output_dir = Path(args.output_dir) if args.output_dir else pcb_file.parent / "thermal_output"
    output_dir = base_output_dir / pcb_file.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output Directory: {output_dir}")
    
    # ==========================================================================
    # STEP 0: Load Inputs
    # ==========================================================================
    ambient_from_json = None
    
    if args.power_map:
        with open(args.power_map, 'r') as f:
            power_map = json.load(f)
            
        if "ambient_temperature" in power_map:
            try:
                ambient_from_json = float(power_map["ambient_temperature"])
                print(f"Found Ambient Temperature in JSON: {ambient_from_json} K")
                del power_map["ambient_temperature"]
            except ValueError:
                pass
        print(f"Loaded power map from: {args.power_map}")
    else:
        print("\n" + "="*60)
        print("USER INPUT REQUIRED: Component Power Map")
        print("="*60)
        print("Enter component power dissipation in Watts (or 'done').")
        
        power_map = {}
        while True:
            entry = input("  > ").strip()
            if entry.lower() == 'done':
                break
            if '=' in entry:
                ref, power = entry.split('=', 1)
                try:
                    power_map[ref.strip()] = float(power.strip())
                except ValueError:
                    print(f"    Invalid power value: {power}")
            else:
                print("    Use format: REF=POWER")
                
        # Save power map
        power_map_file = output_dir / "power_map.json"
        with open(power_map_file, 'w') as f:
            json.dump(power_map, f, indent=2)
            
    # Determine Ambient T
    if args.ambient_t is not None:
        ambient_t = args.ambient_t
    elif ambient_from_json is not None:
        ambient_t = ambient_from_json
    else:
        ambient_t = DEFAULT_AMBIENT_TEMPERATURE
        
    print(f"Ambient Temperature: {ambient_t} K")
    
    # Run Pipeline
    try:
        run_full_pipeline(pcb_file, power_map, ambient_t, output_dir)
    except Exception as e:
        print(f"Pipeline Failed: {e}")
        sys.exit(1)
    

if __name__ == "__main__":
    main()
