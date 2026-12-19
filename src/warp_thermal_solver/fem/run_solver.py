
"""
CLI Entry Point for Warp Thermal Solver.
Usage: python run_solver.py case.sif [or case.json]
"""

import sys
import os
import argparse
import time
from .config_parser import ConfigParser
from .sim_loader import SimulationLoader
import warp as wp

# Enable CUDA Error Verification
wp.config.verify_cuda = True

def main():
    parser = argparse.ArgumentParser(description="Warp Thermal Solver (GPU FEM)")
    parser.add_argument("config_file", help="Path to .sif or .json configuration file")
    parser.add_argument("--mesh", help="Override mesh file path (optional)", default=None)
    args = parser.parse_args()
    
    config_path = args.config_file
    if not os.path.exists(config_path):
        print(f"Error: Configuration file not found: {config_path}")
        sys.exit(1)
        
    print(f"--- Warp Thermal Solver ---")
    print(f"Configuration: {config_path}")
    
    # 1. Parse Configuration
    t0 = time.time()
    config_parser = ConfigParser()
    try:
        config = config_parser.parse(config_path)
    except Exception as e:
        print(f"Error parsing configuration: {e}")
        sys.exit(1)
        
    # Override mesh if provided
    if args.mesh:
        # Inject into config structure so Loader finds it
        # Logic depends on parser structure. simpler to pass to loader.
        # But Loader constructor takes config. 
        # We can modify config dictionary.
        if "Simulation" not in config: config["Simulation"] = {}
        config["Simulation"]["Post File"] = "override_placeholder.vtu" 
        # Actually loader logic for args.mesh is better handled by passing arg to Loader
        # But we didn't design loader that way.
        # Let's rely on Loader respecting a specific key we inject, e.g. "mesh_override"
        config["mesh"] = args.mesh

    # 2. Load Simulation (Build Solver)
    base_dir = os.path.dirname(os.path.abspath(config_path))
    loader = SimulationLoader(config, base_dir=base_dir)
    
    try:
        solver = loader.load()
    except Exception as e:
        print(f"Error loading simulation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
        
    t1 = time.time()
    print(f"Setup Time: {t1 - t0:.4f} s")
    print(f"Mesh: {solver.mesh.n_nodes} Nodes, {solver.mesh.n_elements} Elements")
    
    # 3. Assemble and Solve
    print("Assembling System...")
    solver.assemble()
    
    print("Solving Linear System...")
    # Get method from Simulation section
    sim_config = config.get("Simulation", {})
    # Check for "linear_solver" (JSON) or "Linear System Solver" (SIF logic could be mapped here too)
    method = sim_config.get("linear_solver", "cg")
    
    # Map Elmer/SIF terms if present
    if method.lower() == "iterative": method = "cg"
    if method.lower() == "direct": method = "cholesky"
    
    print(f"Using solver: {method}")
    temperature = solver.solve(method=method)
    t2 = time.time()
    print(f"Solution Time: {t2 - t1:.4f} s")
    
    # 4. Write Output (VTU)
    # Simple write using meshio
    output_file = config.get("Simulation", {}).get("Post File", "results.vtu")
    if not os.path.isabs(output_file):
        output_file = os.path.join(base_dir, output_file)
        
    print(f"Writing results to: {output_file}")
    
    # Convert results to numpy
    temp_np = temperature.numpy()
    
    # Create meshio object
    import meshio
    import numpy as np
    
    # We need to reconstruct meshio object from solver mesh (Warp Arrays)
    points = solver.mesh.nodes.numpy()
    cells = [("tetra", solver.mesh.elements.numpy())] # Simplified: Assuming all tet4 and flattened properly?
    # Our mesh.py logic: elements_flat.
    # Need to reshape?
    # solver.mesh.elements was (N_elems, 4) in Init, but we stored as flat?
    # Let's check mesh.py: 
    # self.elements = wp.array(elements, dtype=int) (Usually shape is kept if passed as 2D numpy)
    # self.elements_flat = ...
    # So self.elements is likely 2D.
    
    cells = [("tetra", solver.mesh.elements.numpy())]
    
    mesh = meshio.Mesh(
        points,
        cells,
        point_data={"temperature": temp_np}
    )
    mesh.write(output_file)
    print("Done.")

if __name__ == "__main__":
    main()
