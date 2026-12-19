import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
import pyvista as pv
from matplotlib.colors import LogNorm

def plot_geometry_overlay(data, output_path):
    """
    Overlay Geometry contours (Components) on Thermal Map.
    """
    base_dir = os.path.dirname(output_path)
    mat_path = os.path.join(base_dir, "materials_256.raw")
    if not os.path.exists(mat_path):
        print(f"Warning: Material map {mat_path} not found. Using Thermal features.")
        geometry = data
    else:
        print(f"Loading Material Map {mat_path} for overlay...")
        try:
             mat_raw = np.fromfile(mat_path, dtype=np.uint8).reshape(data.shape)
             geometry = mat_raw
        except Exception as e:
            print(f"Failed to load materials: {e}")
            geometry = data

    # 1. Compute Top-Down Height Map
    nz, ny, nx = geometry.shape
    z_indices = np.arange(nz).reshape(nz, 1, 1)
    is_solid = (geometry > 0)
    masked_z = np.where(is_solid, z_indices, -1)
    height_map = np.max(masked_z, axis=0) # [y, x]
    
    # 2. Detect Edges
    gy, gx = np.gradient(height_map)
    edges = np.sqrt(gx**2 + gy**2)
    edge_mask = edges > 0.5 
    
    # 3. Get Surface Temperature
    safe_z = np.maximum(height_map, 0)
    y_idx, x_idx = np.indices((ny, nx))
    surface_temp = data[safe_z, y_idx, x_idx]
    
    # 4. Plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    d_min = np.min(data)
    d_max = np.max(data)
    if d_min <= 0: d_min = 1.0
    
    norm = LogNorm(vmin=d_min, vmax=d_max)
    
    im = ax.imshow(surface_temp, origin='lower', cmap='inferno', norm=norm)
    fig.colorbar(im, ax=ax, label="Surface Temperature [K]")
    
    # Overlay Edges
    clean_edges = np.zeros((ny, nx, 4))
    clean_edges[edge_mask] = [1, 1, 1, 0.5] # White
    
    ax.imshow(clean_edges, origin='lower')
    ax.set_title("Thermal Map with Component Outlines")
    
    # Invert Y axis if needed? No, origin='lower' is standard for maps usually.
    
    plt.savefig(output_path)
    plt.close() # Clean up
    print(f"Saved Geometry Overlay to {output_path}")

def plot_projections(data, output_path):
    """
    Generate 2D Board Projections (Top, Bottom, MIP)
    """
    Nz, Ny, Nx = data.shape
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    # 1. Top Surface (Last Z layer)
    top_view = data[-1, :, :]
    im0 = axes[0, 0].imshow(top_view, origin='lower', cmap='inferno')
    axes[0, 0].set_title("Top Layer (Board View)")
    fig.colorbar(im0, ax=axes[0, 0], label="T [K]")

    # 2. Bottom Surface (First Z layer)
    bot_view = data[0, :, :]
    im1 = axes[0, 1].imshow(bot_view, origin='lower', cmap='inferno')
    axes[0, 1].set_title("Bottom Layer (Board View)")
    fig.colorbar(im1, ax=axes[0, 1], label="T [K]")

    # 3. Max Intensity Projection (Through-Board X-Ray)
    # Max T along Z-axis
    mip_view = np.max(data, axis=0)
    im2 = axes[1, 0].imshow(mip_view, origin='lower', cmap='inferno')
    axes[1, 0].set_title("Max Temp Projection (Heat X-Ray)")
    fig.colorbar(im2, ax=axes[1, 0], label="T [K]")
    
    # 4. Side View (XZ MIP) - Max T along Y-axis
    side_view = np.max(data, axis=1)
    im3 = axes[1, 1].imshow(side_view, origin='lower', cmap='inferno', aspect='auto') # Aspect auto for Z-scale
    axes[1, 1].set_title("Side Profile (Max T projection)")
    axes[1, 1].set_xlabel("X")
    axes[1, 1].set_ylabel("Z")
    fig.colorbar(im3, ax=axes[1, 1], label="T [K]")
    
    plt.suptitle(f"Thermal Board Analysis (Max T: {np.max(data):.1f} K)")
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved Projections to {output_path}")

def plot_3d(data, output_path):
    """
    Generate 3D Volume Render/Isosurface using PyVista
    """
    # Create grid
    grid = pv.ImageData()
    grid.dimensions = np.array(data.shape) + 1
    grid.spacing = (1, 1, 1) # Voxel units
    
    # Flatten data (PyVista uses F-order by default for VTK compatibility usually, or C? Flatten is generic)
    # PyVista expects cell data or point data.
    # If dimensions = shape+1, these are cell data.
    grid.cell_data["Temperature"] = data.flatten(order="F") 
    
    # Setup plotter (Off-screen)
    pl = pv.Plotter(off_screen=True, window_size=[1024, 768])
    pl.set_background("black")
    
    # Volume Rendering
    # Opacity: Transparent for low T, Opaque for high T
    # Color: Inferno-like
    
    dmin = data.min()
    dmax = data.max()
    
    # Volume
    pl.add_volume(grid, cmap="inferno", opacity="linear", shade=True)
    
    # Add outlines
    pl.add_mesh(grid.outline(), color="white")
    
    # Camera
    pl.camera_position = 'iso'
    pl.add_axes()
    
    # Save
    pl.screenshot(output_path)
    print(f"Saved 3D Render to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Visualize Thermal Solver Output")
    parser.add_argument("--input", type=str, default="output/thermal_map.npy")
    parser.add_argument("--output", type=str, default="output/thermal_visualization.png")
    parser.add_argument("--mode", type=str, default="2d", choices=["2d", "3d", "both"], help="vis mode")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} not found.")
        return

    print(f"Loading {args.input}...")
    data = np.load(args.input)
    print(f"Data Shape: {data.shape}")
    print(f"Temperature Range: {np.min(data):.2f} - {np.max(data):.2f}")

    # Output paths
    base, ext = os.path.splitext(args.output)
    
    if args.mode in ["2d", "both"]:
        plot_projections(data, base + "_projections" + ext)
        plot_geometry_overlay(data, base + "_overlay" + ext)
    
    if args.mode in ["3d", "both"]:
        try:
            plot_3d(data, base + "_3d" + ext)
        except Exception as e:
            print(f"3D Rendering Failed (Display/Driver issue?): {e}")

if __name__ == "__main__":
    main()
