"""
Gerber File Generator for PCB Thermal Simulation.
Generates Gerber files from KiCad PCB using kicad-cli.
"""

import subprocess
import shutil
from pathlib import Path


def generate_gerbers(pcb_file, output_dir=None):
    """
    Generate Gerber files from a KiCad PCB file.
    
    Args:
        pcb_file: Path to .kicad_pcb file
        output_dir: Output directory (default: generated-gerbers/ next to PCB)
    
    Returns:
        dict with paths to generated files
    """
    pcb_path = Path(pcb_file).resolve()
    
    if not pcb_path.exists():
        raise FileNotFoundError(f"PCB file not found: {pcb_path}")
    
    if output_dir is None:
        output_dir = pcb_path.parent / "generated-gerbers"
    else:
        output_dir = Path(output_dir)
    
    # Clean and create output directory
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Generating Gerbers from: {pcb_path}")
    print(f"Output directory: {output_dir}")
    
    result = {
        "output_dir": output_dir,
        "gerber_files": [],
        "drill_files": [],
        "job_file": None,
        "edge_cuts": None,
        "copper_layers": []
    }
    
    # 1. Generate all Gerber layers (including copper, mask, silk, edge cuts)
    print("\n[1/3] Generating Gerber layers...")
    gerber_cmd = [
        "kicad-cli", "pcb", "export", "gerbers",
        "--output", str(output_dir) + "/",
        "--layers", "F.Cu,B.Cu,F.Paste,B.Paste,F.SilkS,B.SilkS,F.Mask,B.Mask,Edge.Cuts",
        "--include-border-title",
        "--use-drill-file-origin",
        str(pcb_path)
    ]
    
    try:
        subprocess.run(gerber_cmd, check=True, capture_output=True, text=True)
        print("  ✓ Gerber layers generated")
    except subprocess.CalledProcessError as e:
        print(f"  ✗ Error generating Gerbers: {e.stderr}")
        raise
    
    # 2. Generate Gerber Job file (.gbrjob)
    print("\n[2/3] Generating Gerber Job file...")
    job_cmd = [
        "kicad-cli", "pcb", "export", "gerbers",
        "--output", str(output_dir) + "/",
        "--layers", "F.Cu",  # Need at least one layer
        "--gerber-job-file",
        str(pcb_path)
    ]
    
    try:
        subprocess.run(job_cmd, check=True, capture_output=True, text=True)
        print("  ✓ Gerber Job file generated")
    except subprocess.CalledProcessError as e:
        print(f"  ✗ Error generating Job file: {e.stderr}")
    
    # 3. Generate Drill files
    print("\n[3/3] Generating Drill files...")
    drill_cmd = [
        "kicad-cli", "pcb", "export", "drill",
        "--output", str(output_dir) + "/",
        "--format", "gerber",
        "--excellon-units", "mm",
        str(pcb_path)
    ]
    
    try:
        subprocess.run(drill_cmd, check=True, capture_output=True, text=True)
        print("  ✓ Drill files generated")
    except subprocess.CalledProcessError as e:
        print(f"  ✗ Error generating Drill files: {e.stderr}")
    
    # Collect generated files
    for f in output_dir.iterdir():
        fname = f.name.lower()
        if f.suffix == ".gbrjob":
            result["job_file"] = f
        elif "edge" in fname or "cuts" in fname or f.suffix == ".gm1":
            result["edge_cuts"] = f
        elif "f_cu" in fname or "f.cu" in fname:
            result["copper_layers"].append(f)
            result["gerber_files"].append(f)
        elif "b_cu" in fname or "b.cu" in fname:
            result["copper_layers"].append(f)
            result["gerber_files"].append(f)
        elif f.suffix in [".gbr", ".gtl", ".gbl", ".gts", ".gbs", ".gto", ".gbo"]:
            result["gerber_files"].append(f)
        elif f.suffix in [".drl", ".xln"]:
            result["drill_files"].append(f)
    
    # Summary
    print("\n" + "="*50)
    print("Generated Files Summary:")
    print("="*50)
    print(f"  Gerber files: {len(result['gerber_files'])}")
    print(f"  Copper layers: {len(result['copper_layers'])}")
    for cl in result['copper_layers']:
        print(f"    - {cl.name}")
    print(f"  Drill files: {len(result['drill_files'])}")
    print(f"  Job file: {result['job_file'].name if result['job_file'] else 'Not found'}")
    print(f"  Edge Cuts: {result['edge_cuts'].name if result['edge_cuts'] else 'Not found'}")
    print("="*50)
    
    return result


def run(pcb_file, output_dir=None):
    """CLI entry point."""
    return generate_gerbers(pcb_file, output_dir)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python generate_gerbers.py <pcb_file> [output_dir]")
        sys.exit(1)
    
    pcb_file = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    
    result = generate_gerbers(pcb_file, output_dir)
    print(f"\nDone! Files in: {result['output_dir']}")
