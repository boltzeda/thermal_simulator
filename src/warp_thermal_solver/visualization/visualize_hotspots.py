
import sys
import os
import argparse
import pyvista as pv
import numpy as np

def main():
    parser = argparse.ArgumentParser(description="Visualize Thermal Results and Hotspots")
    parser.add_argument("vtu_file", help="Path to results.vtu file")
    parser.add_argument("--output", "-o", default="hotspot_map.png", help="Output image file")
    args = parser.parse_args()

    vtu_path = args.vtu_file
    if not os.path.exists(vtu_path):
        print(f"Error: File not found: {vtu_path}")
        sys.exit(1)

    print(f"Loading {vtu_path}...")
    mesh = pv.read(vtu_path)
    
    print(f"Mesh Stats: {mesh.n_points} points, {mesh.n_cells} cells")
    bounds = mesh.bounds
    print(f"Bounds: X[{bounds[0]:.4f}, {bounds[1]:.4f}], Y[{bounds[2]:.4f}, {bounds[3]:.4f}], Z[{bounds[4]:.4f}, {bounds[5]:.4f}]")
    
    # Check scalar
    scalar_name = "temperature"
    if scalar_name not in mesh.point_data:
        # try case insensitive
        for k in mesh.point_data.keys():
            if k.lower() == "temperature":
                scalar_name = k
                break
    
    if scalar_name not in mesh.point_data:
        print("Error: 'temperature' scalar not found in result file.")
        print(f"Available arrays: {mesh.point_data.keys()}")
        sys.exit(1)
        
    temps = mesh.point_data[scalar_name]
    t_min = np.min(temps)
    t_max = np.max(temps)
    
    print(f"Temperature Range: {t_min:.2f} K to {t_max:.2f} K")
    print(f"                   {t_min-273.15:.2f} C to {t_max-273.15:.2f} C")
    
    # Convert to Celsius for display
    mesh["Temperature (C)"] = temps - 273.15
    scalar_name = "Temperature (C)"
    t_min_c = t_min - 273.15
    t_max_c = t_max - 273.15

    # Visualization
    pl = pv.Plotter(off_screen=True, window_size=[2000, 1600]) # Larger resolution for quality
    pl.set_background("white") 
    
    # Plot Temperature
    pl.add_mesh(mesh, scalars=scalar_name, cmap="jet", show_edges=False, opacity=1.0)
    
    # Overlay Mesh Feature Edges
    try:
        edges = mesh.extract_feature_edges(boundary_edges=True, non_manifold_edges=True, 
                                           feature_edges=True, manifold_edges=False)
        pl.add_mesh(edges, color="white", line_width=1, opacity=0.3)
    except Exception as e:
        print(f"Warning: Could not extract edges: {e}")

    # -------------------------------------------------------------------------
    # Overlay Components
    # -------------------------------------------------------------------------
    import json
    
    # Look for geometry file - try pcb_geometry.json first (pipeline output), then geometry.json
    geometry_path = os.path.join(os.path.dirname(vtu_path), "pcb_geometry.json")
    if not os.path.exists(geometry_path):
        geometry_path = os.path.join(os.path.dirname(vtu_path), "geometry.json")
    
    # Bounds for Camera
    cam_min_x = float('inf')
    cam_max_x = float('-inf')
    cam_min_y = float('inf')
    cam_max_y = float('-inf')
    has_components = False
    
    if os.path.exists(geometry_path):
        print(f"Loading geometry from {geometry_path}...")
        try:
            with open(geometry_path, 'r') as f:
                geo_data = json.load(f)
            
            # OVERLAY COMPONENTS
            components = geo_data.get("components", [])
            outline = geo_data.get("outline", {})
            print(f"Found {len(components)} components to overlay.")
            
            # Get KiCad origin for coordinate transformation (same as mesh generator)
            kicad_origin_x = outline.get("min_x", 0)
            kicad_origin_y = outline.get("min_y", 0)
            
            # Z-offset: 0.5mm above max Z to prevent Z-fighting and ensure visibility
            z_max = bounds[5]
            z_overlay = z_max + 0.0005 
            
            for comp in components:
                ref = comp.get("ref", "?")
                
                # Dimensions (mm -> m)
                w = comp.get("width", 0) * 0.001
                h = comp.get("height", 0) * 0.001
                
                # Position (mm -> m)
                # Transform from KiCad absolute coords to mesh coords (same as mesh generator):
                # mesh coords are normalized to (0,0), so subtract KiCad origin
                x_raw = comp.get("x", 0)
                y_raw = comp.get("y", 0)
                
                x = (x_raw - kicad_origin_x) * 0.001
                y = (y_raw - kicad_origin_y) * 0.001
                
                # No Y-flip needed since mesh uses same coordinate system
                rot = comp.get("rotation", 0)
                
                # Update Bounds for auto-crop
                # Simple approximation: center +/- half dimension
                # (Ignoring rotation for bounding box calculation to suffice)
                cam_min_x = min(cam_min_x, x - w/2)
                cam_max_x = max(cam_max_x, x + w/2)
                cam_min_y = min(cam_min_y, y - h/2)
                cam_max_y = max(cam_max_y, y + h/2)
                has_components = True
                
                # Create Plane with resolution=1 to get a simple box (no internal grid)
                # Note: width/height in pcb_geometry.json are ALREADY rotated 
                # (KiCad extractor applies rotation when computing bounds), so we don't apply rotation here
                plane = pv.Plane(center=(x, y, z_overlay), direction=(0, 0, 1), 
                                 i_size=w, j_size=h, i_resolution=1, j_resolution=1)
                
                # STYLE:
                # Thick Black Lines
                pl.add_mesh(plane, style='wireframe', color='black', line_width=4, opacity=1.0)
                
                # Label
                pl.add_point_labels([(x, y, z_overlay)], [ref], 
                                    point_size=0, 
                                    font_size=18,  # Increased Font Size
                                    text_color="white", 
                                    shape_color="black",
                                    fill_shape=True,
                                    shape="rounded_rect",
                                    always_visible=True)
                
        except Exception as e:
            print(f"Warning: Failed to process geometry overlay: {e}")
    else:
        print(f"No geometry.json found at {geometry_path}, skipping component overlay.")

    # -------------------------------------------------------------------------
    
    # SETUP CAMERA to MATCH COMPONENT CLUSTER
    pl.enable_parallel_projection()
    
    if has_components:
        # We found components, so crop to them
        # Add Margin (e.g. 5mm)
        margin = 0.005
        bx_min = cam_min_x - margin
        bx_max = cam_max_x + margin
        by_min = cam_min_y - margin
        by_max = cam_max_y + margin
        
        print(f"Auto-Crop to Components (m): X[{bx_min:.4f}, {bx_max:.4f}], Y[{by_min:.4f}, {by_max:.4f}]")
    
    else:
        # Fallback to mesh bounds/geometry outline if no components found
        # (This handles the case where maybe there are no components or parsing failed)
        # Try to use geometry outline if we didn't use components
        pass # The previous variables are undefined, need logic...
        # Just use mesh bounds
        bounds = mesh.bounds
        bx_min, bx_max, by_min, by_max = bounds[0], bounds[1], bounds[2], bounds[3]
        print("Using Mesh Bounds for Camera (No components components/ROI found)")

    # Center of view
    cx = (bx_min + bx_max) / 2
    cy = (by_min + by_max) / 2
    
    width = bx_max - bx_min
    height = by_max - by_min
    
    # Calculate Aspect Ratio
    if height > 0:
        aspect = width / height
    else:
        aspect = 1.0
        
    # Dynamically Resize Window to match Aspect Ratio
    # Base dimension: 2000px
    if width >= height:
        win_w = 2000
        win_h = int(2000 / aspect)
    else:
        win_h = 2000
        win_w = int(2000 * aspect)
        
    print(f"View Dimensions: {width*1000:.1f}x{height*1000:.1f} mm")
    print(f"Setting Window Size to match Aspect Ratio {aspect:.2f}: {win_w}x{win_h}")
    pl.window_size = [win_w, win_h]
    
    # Set camera position directly above center
    pl.camera_position = [
        (cx, cy, 1.0), # Camera high above
        (cx, cy, 0.0), # Looking at center
        (0, 1, 0)      # Up direction
    ]
    
    # Set Scale (Zoom) - EXACT FIT
    pl.camera.parallel_scale = height / 2
            
    print(f"Camera focus set to center: ({cx:.4f}, {cy:.4f})")

    # Highlight Max Temp Point
    max_idx = np.argmax(temps)
    max_pos = mesh.points[max_idx]
    
    label_text = f"{t_max_c:.1f} °C"
    pl.add_point_labels([max_pos], [label_text], 
                        point_size=10, 
                        point_color="red", 
                        text_color="black", 
                        fill_shape=True, 
                        shape="rounded_rect", 
                        font_size=20, # Larger Font
                        shape_color="white") 
    
    out_path = args.output
    if os.path.dirname(out_path) == "":
        out_path = os.path.join(os.path.dirname(vtu_path), out_path)
        
    pl.screenshot(out_path, transparent_background=True)
    print(f"Saved visualization to {out_path}")

if __name__ == "__main__":
    main()
