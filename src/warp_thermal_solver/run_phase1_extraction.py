"""
Phase 1: PCB Extraction Pipeline.

Extracts component data from KiCad PCB files for frontend display.
Generates gerbers, pcb_geometry.json, and component_list.json.

Usage (run from src directory):
    python run_phase1_extraction.py <pcb_file.kicad_pcb> [--output_dir <output_dir>]
    
Output:
    - gerbers/           : Generated Gerber files
    - pcb_geometry.json  : Full PCB geometry data
    - component_list.json: List of component references (for DB upload)
"""

import sys
import json
import argparse
from pathlib import Path

# Since we are in src/warp_thermal_solver, we need to add src to path
# to import from warp_thermal_solver package as if it were installed
sys.path.insert(0, str(Path(__file__).parent.parent))

from warp_thermal_solver.geometry.generate_gerbers import generate_gerbers
from warp_thermal_solver.geometry.extract_kicad import run_with_gerber_gen, generate_component_list


def run_extraction(pcb_file: Path, output_dir: Path) -> dict:
    """
    Extract PCB data for frontend display.
    
    Args:
        pcb_file: Path to .kicad_pcb file
        output_dir: Directory to save outputs
        
    Returns:
        Dictionary with paths to generated files
    """
    pcb_file = Path(pcb_file).resolve()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"PCB File: {pcb_file}")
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
    
    # Save component list in the same directory as the PCB file (input directory)
    component_list_file = pcb_file.parent / "component_list.json"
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
    
    return {
        "component_list": str(component_list_file),
        "pcb_geometry": str(geometry_file),
        "gerber_dir": str(gerber_dir),
        "output_dir": str(output_dir)
    }


def main():
    parser = argparse.ArgumentParser(
        description="Phase 1: Extract PCB data for frontend display",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_phase1_extraction.py ../data/tutorial_board/tutorial_board.kicad_pcb
  python run_phase1_extraction.py board.kicad_pcb --output_dir ../thermal_output
        """
    )
    parser.add_argument("pcb_file", help="Path to .kicad_pcb file")
    parser.add_argument("--output_dir", "-o", help="Output directory (default: thermal_output in PCB folder)")
    args = parser.parse_args()
    
    pcb_file = Path(args.pcb_file).resolve()
    if not pcb_file.exists():
        print(f"Error: PCB file not found: {pcb_file}")
        sys.exit(1)
    
    # Default output directory: thermal_output in same folder as PCB file
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = pcb_file.parent / "thermal_output"
    
    try:
        result = run_extraction(pcb_file, output_dir)
        print(f"\nComponent list ready for DB upload: {result['component_list']}")
    except Exception as e:
        print(f"Extraction failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
