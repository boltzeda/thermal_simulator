
import os
import sys
from pathlib import Path

# Ensure we can import start_thermal
sys.path.append(os.getcwd())

try:
    from start_thermal import thermal_fun
except ImportError as e:
    print(f"Failed to import start_thermal: {e}")
    sys.exit(1)

def verify():
    print("=== Pipeline Verification: Independent Run ===")
    
    # Define Inputs
    base_dir = Path(os.getcwd())
    pcb_file = base_dir / "data" / "ai-camera.kicad_pcb"
    power_file = base_dir / "data" / "ai_camera_power.json"
    
    if not pcb_file.exists():
        print(f"Error: Test PCB not found at {pcb_file}")
        sys.exit(1)
        
    if not power_file.exists():
        print(f"Error: Test Power Map not found at {power_file}")
        sys.exit(1)
        
    print(f"PCB: {pcb_file}")
    print(f"Power: {power_file}")
    
    board_name = "test_run_verif"
    
    try:
        print("\n--> Calling thermal_fun...")
        output_files = thermal_fun(board_name, str(pcb_file), str(power_file))
        
        print("\n=== SUCCESS ===")
        print("Returned Files:")
        for f in output_files:
            print(f" - {f}")
            
    except SystemExit as e:
        print(f"\nCaught SystemExit: {e}")
        if e.code != 0:
            print("Pipeline exited with error.")
    except Exception as e:
        print(f"\n=== FAILURE ===")
        print(f"Exception: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    verify()
