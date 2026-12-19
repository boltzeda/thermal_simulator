
import sys
import os
import argparse
import gmsh
import pyvista as pv
import numpy as np
import colorsys

def generate_view(mesh, view_type, output_file, components_only=False):
    print(f"Generating {view_type} view: {output_file}")
    
    pl = pv.Plotter(off_screen=True, window_size=[1024, 768])
    pl.set_background("white")
    
    # 1. Identify Physical ID Array
    phys_arr = None
    scalar_name = None
    
    keys = mesh.cell_data.keys()
    # print(f"  Available Cell Data: {keys}")
    
    # Check candidates
    if "gmsh:physical" in keys:
        scalar_name = "gmsh:physical"
    elif "PhysicalId" in keys:
        scalar_name = "PhysicalId"
    elif "CellEntityIds" in keys: 
        scalar_name = "CellEntityIds"
        
    if scalar_name:
        phys_arr = mesh.cell_data[scalar_name]
        # Inspect for heuristic check (omitted for brevity)
    
    # FILTERING
    if components_only and phys_arr is not None:
         print("  Filtering: Components Only")
         # Components are >=3 and != 101, excluding FR4(1) and Copper(2)
         mask = (phys_arr >= 3) & (phys_arr != 101)
         
         mesh = mesh.extract_cells(mask)
         
         # Re-acquire phys_arr from the NEW mesh
         if scalar_name in mesh.cell_data:
             phys_arr = mesh.cell_data[scalar_name]
         else:
             phys_arr = None

    # 2. Assign Colors
    if phys_arr is not None:
        unique_ids = np.unique(phys_arr)
        # Filter out 0
        unique_ids = unique_ids[unique_ids > 0]
        # print(f"  Found Unique IDs for Coloring: {unique_ids}")
        
        colors = np.zeros((mesh.n_cells, 3), dtype=np.uint8)
        colors[:] = [200, 200, 200]
        
        palette = [
            [50, 100, 255],  # Blue
            [255, 50, 50],   # Red
            [255, 200, 0],   # Yellow
            [200, 50, 200],  # Purple
            [50, 255, 200],  # Cyan
            [255, 100, 150], # Pink
        ]
        
        for pid in unique_ids:
            mask = (phys_arr == pid)
            if pid == 1: # FR4 - Light Board
                colors[mask] = [240, 240, 240] # Light Gray/White
            elif pid == 2: # Copper
                colors[mask] = [184, 115, 51] # Keep Copper distinctive
            elif pid >= 3 and pid != 101: # Components (Physical IDs 3+, excluding 101)
                # Generate distinct color using Golden Ratio on Hue to avoid repetition
                # Dark colors for components (Low Value)
                h = (pid * 0.618033988749895) % 1.0
                s = 0.7 + (pid % 3) * 0.1  # High Saturation 0.7 - 0.9
                v = 0.3 + (pid % 2) * 0.2  # Low Brightness 0.3 - 0.5 (Dark)
                
                rgb_float = colorsys.hsv_to_rgb(h, s, v)
                rgb = [int(c * 255) for c in rgb_float]
                colors[mask] = rgb
            elif pid >= 101: # Boundaries
                colors[mask] = [150, 150, 150]
        
        pl.add_mesh(mesh, scalars=colors, rgb=True, show_edges=True, edge_color="black", opacity=0.9, line_width=0.5)
        # Add legend text
        pl.add_text("Components Only (IDs > 2)", 
                    position="upper_left", font_size=10, color="black")
    else:
        print("  No Physical IDs found. Using default color.")
        pl.add_mesh(mesh, color="tan", show_edges=True, opacity=0.9, line_width=0.5)

    pl.add_axes()
    
    if view_type == "top":
        pl.view_xy()
    elif view_type == "front":
        pl.view_xz()
    elif view_type == "side":
        pl.view_yz()
    elif view_type == "iso":
        pl.view_isometric()
        
    pl.screenshot(output_file)

def main():
    parser = argparse.ArgumentParser(description="Visualize Warp Mesh (Gmsh .msh) using PyVista")
    parser.add_argument("mesh_file", help="Path to .msh file")
    parser.add_argument("--output_dir", "-o", default=".", help="Output directory")
    parser.add_argument("--prefix", "-p", default="mesh_vis", help="Output filename prefix")
    parser.add_argument("--components_only", action="store_true", help="Visualize only components (hide board)")
    args = parser.parse_args()

    mesh_file = args.mesh_file
    if not os.path.exists(mesh_file):
        print(f"Error: File not found: {mesh_file}")
        sys.exit(1)

    print(f"Processing {mesh_file}...")

    temp_vtk = mesh_file + ".temp.vtk"
    
    try:
        # Check if temp vtk already exists to save time? No, might be stale.
        # Check if we can skip gmsh conversion if vtk passed?
        # Script assumes .msh
        
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 1)
        gmsh.open(mesh_file)
        
        # Force saving physical tags?
        # Mesh.SaveElementTagType values: 
        # 1: Elementary entity tag
        # 2: Physical entity tag
        # 3: Partition tag
        gmsh.option.setNumber("Mesh.SaveElementTagType", 2)
        
        print(f"Converting to VTK: {temp_vtk}")
        gmsh.write(temp_vtk)
        gmsh.finalize()
    except Exception as e:
        print(f"Gmsh conversion failed: {e}")
        try: gmsh.finalize() 
        except: pass
        sys.exit(1)

    if not os.path.exists(temp_vtk):
        print("Error: VTK conversion produced no file.")
        sys.exit(1)

    print("Loading into PyVista...")
    try:
        mesh = pv.read(temp_vtk)
        print(f"Mesh Stats: {mesh.n_points} points, {mesh.n_cells} cells")
        
        os.makedirs(args.output_dir, exist_ok=True)
        
        views = ["top", "front", "iso"]
        
        for v in views:
            out_name = os.path.join(args.output_dir, f"{args.prefix}_{v}.png")
            generate_view(mesh, v, out_name, components_only=args.components_only)
            
        print("Visualization complete.")
        
    except Exception as e:
        print(f"Visualization failed: {e}")
    finally:
        if os.path.exists(temp_vtk):
            os.remove(temp_vtk)
            print("Cleaned up temp files.")

if __name__ == "__main__":
    main()
