
import os
import sys
import json
from pathlib import Path
import shutil

# Add src to path to ensure imports work
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Import standalone phase scripts
from warp_thermal_solver.run_phase1_extraction import run_extraction
from warp_thermal_solver.run_phase2_simulation import run_simulation
from warp_thermal_solver.materials import DEFAULT_AMBIENT_TEMPERATURE


class ThermalOrchestrator:
    """
    Orchestrates the thermal simulation workflow, splitting it into valid phases:
    1. Extraction (Component list generation for DB)
    2. Simulation (Full thermal analysis)
    """

    def extract_components(self, input_dir: Path) -> dict:
        """
        Run Phase 1: Extraction only.
        Used by 'extract_components' task to populate DB.
        
        Args:
            input_dir: Directory containing .kicad_pcb file
            
        Returns:
            Dictionary with paths to generated files (component_list, etc.)
        """
        input_path = Path(input_dir).resolve()
        
        # Find PCB file
        pcb_file = self._find_pcb_file(input_path)
        
        # Output directory is inside input directory by default
        # But for this task, main.py might expect specific structure.
        # We'll use a standard local output folder strategy.
        experiment_id = input_path.name
        output_dir = input_path / f"{experiment_id}_output"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"[ORCHESTRATOR] Starting Extraction for {pcb_file.name}")
        
        # Run Phase 1
        results = run_extraction(pcb_file, output_dir)
        
        return results

    def run_simulation(self, input_dir: Path, ambient_t: float = None) -> list:
        """
        Run Phase 2: Simulation only.
        Expects Phase 1 (extract_components) to have been run first.
        
        Args:
            input_dir: Directory containing .kicad_pcb and power_map.json
            
        Returns:
            List of output file paths (hotspot map, gerbers, etc.)
        """
        input_path = Path(input_dir).resolve()
        
        # Find PCB file
        pcb_file = self._find_pcb_file(input_path)
        if not pcb_file.is_relative_to(input_path):
            raise FileNotFoundError(
                f"PCB file {pcb_file} not found in {input_path}. "
                "Please ensure the PCB file is in the same directory as the power map file."
            )
        # Run Phase 1 extraction first to ensure geometry files exist
        print("[ORCHESTRATOR] Running Phase 1: Extraction before simulation...")
        self.extract_components(input_path)
        
        # Setup Output Directory
        experiment_id = input_path.name
        output_dir = input_path / f"{experiment_id}_output"
        
        print(f"[ORCHESTRATOR] Starting Simulation for {pcb_file.name}")
        
        # ---------------------------------------------------------------------
        # Step 1: Prepare Power Map
        # ---------------------------------------------------------------------
        # Power map should be in the same directory as the PCB file (input_dir)
        power_map_file = input_path / "power_map.json"
        
        if not power_map_file.exists():
            raise FileNotFoundError(
                f"power_map.json not found in {input_path}. "
                "Please ensure the power map file is in the same directory as the PCB file."
            )
        
        # ---------------------------------------------------------------------
        # Step 1b: Resolve Ambient Temperature
        # ---------------------------------------------------------------------
        # Priority: 1) Explicit argument  2) power_map.json  3) Default (25°C)
        if ambient_t is None:
            with open(power_map_file, 'r') as f:
                power_map_data = json.load(f)
            ambient_t = power_map_data.get("ambient_temperature")
            if ambient_t is not None:
                print(f"[ORCHESTRATOR] Using ambient_temperature from power_map.json: {ambient_t} K")
            else:
                ambient_t = DEFAULT_AMBIENT_TEMPERATURE
                print(f"[ORCHESTRATOR] No ambient_temperature found. Using default: {ambient_t} K (25°C)")
        else:
            print(f"[ORCHESTRATOR] Using provided ambient_temperature: {ambient_t} K")
        
        # ---------------------------------------------------------------------
        # Step 2: Run Simulation (Phase 2)
        # ---------------------------------------------------------------------
        print("[ORCHESTRATOR] Phase 2: Running Thermal Simulation...")
        results_vtu = run_simulation(pcb_file, power_map_file, output_dir, ambient_t)
        
        # ---------------------------------------------------------------------
        # Step 4: Collect Outputs
        # ---------------------------------------------------------------------
        output_files = []

        # VTU simulation result
        if results_vtu and Path(results_vtu).exists():
            output_files.append(str(Path(results_vtu).resolve()))
        
        # Hotspot Map
        hotspot_map = output_dir / "hotspot_map.png"
        if hotspot_map.exists():
            output_files.append(str(hotspot_map.resolve()))
            
        # Gerbers (generated in Step 1)
        gerber_dir = (output_dir/ "gerbers").resolve()
        if gerber_dir.exists():
            gerber_extensions = [
                ".gtl", ".gbl",  # Copper layers
                ".gts", ".gbs",  # Solder mask
                ".gto", ".gbo",  # Silkscreen
                ".gtp", ".gbp",  # Paste/stencil
                ".gm1",
                "NPTH-drl.gbr", "PTH-drl"         # Drill files (Excellon)
                ".gbrjob",       # Job file
            ]
            for f in gerber_dir.iterdir():
                if f.suffix.lower() in gerber_extensions:
                    output_files.append(str(f.resolve()))
            print(f"[INFO] Including {len(output_files) - 1} Gerber files in output")
        return output_files

    def _find_pcb_file(self, input_dir: Path) -> Path:
        """
        Find the .kicad_pcb file in the input directory.
        """
        pcb_files = list(input_dir.glob("*.kicad_pcb"))
        if not pcb_files:
            raise FileNotFoundError(f"No .kicad_pcb file found in {input_dir}")
        if len(pcb_files) > 1:
            print(f"[WARN] Multiple PCB files found in {input_dir}. Using the first one: {pcb_files[0].name}")
        return pcb_files[0]



if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 start_thermal.py <input_directory> [ambient_t]")
        sys.exit(1)
        
    input_dir = sys.argv[1]
    ambient_t = float(sys.argv[2]) if len(sys.argv) > 2 else None
    
    orchestrator = ThermalOrchestrator()
    try:
        results = orchestrator.run_simulation(Path(input_dir))
        print("\nSuccess! Output files:")
        for res in results:
            print(f" - {res}")
    except Exception as e:
        print(f"\nFailed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
