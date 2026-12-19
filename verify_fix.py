
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append("/home/boltzmann6/chip_design/chip_design/warp_thermal_solver/src")

from warp_thermal_solver.visualization.visualize_hotspots import main as viz_main

# Setup args
vtu_path = "/home/boltzmann6/chip_design/chip_design/warp_thermal_solver/data/test_manual_run/output/results_cg.vtu"
# Use a path in the project root to avoid permission issues in the data dir
output_png = "/home/boltzmann6/chip_design/chip_design/warp_thermal_solver/hotspot_map_debug.png"

sys.argv = ['visualize_hotspots', vtu_path, '-o', output_png]

print(f"Running visualization on {vtu_path} -> {output_png}")
try:
    viz_main()
    print("Verification script finished successfully.")
except Exception as e:
    print(f"Verification script failed: {e}")
    sys.exit(1)
