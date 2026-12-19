
"""
KiCad PCB Geometry Extractor.
Parses .kicad_pcb and .gbrjob files to extracting component and stackup data.
"""

import json
import re
import os
import math
from pathlib import Path

def parse_gbrjob(job_file):
    with open(job_file, 'r') as f:
        data = json.load(f)
    
    stackup = []
    current_z = 0.0
    
    material_stackup = data.get("MaterialStackup", [])
    for layer in material_stackup:
        l_type = layer.get("Type")
        l_name = layer.get("Name")
        thickness = layer.get("Thickness", 0.0)
        
        if l_type in ["Copper", "Dielectric"]:
            stackup.append({
                "name": l_name,
                "type": l_type,
                "thickness": thickness,
                "z_bottom": current_z,
                "z_top": current_z + thickness,
                "material": layer.get("Material", "Copper" if l_type == "Copper" else "FR4")
            })
            current_z += thickness
            
    return stackup

def parse_gerber_outline(gerber_file):
    """Parse Edge.Cuts Gerber file for board outline (Profile aperture only).
    
    The Edge_Cuts Gerber file may contain text annotations, dimension marks,
    tick labels, etc. in addition to the actual board outline. We filter to
    only use coordinates drawn with the Profile aperture (AperFunction,Profile)
    to get the true board boundary.
    """
    with open(gerber_file, 'r') as f:
        content = f.read()
    
    # -----------------------------------------------------------------------
    # Strategy: Find the Profile aperture ID, then only collect coordinates
    # drawn while that aperture is selected.
    # -----------------------------------------------------------------------
    
    # Find the Profile aperture (marked by %TA.AperFunction,Profile*%)
    profile_aperture = None
    profile_match = re.search(r'%TA\.AperFunction,Profile\*%\s*%ADD(\d+)', content)
    if profile_match:
        profile_aperture = profile_match.group(1)
        print(f"  Profile aperture found: D{profile_aperture}")
    
    coords = []
    
    if profile_aperture:
        # Parse line by line: track which aperture is currently selected,
        # only collect coordinates when the Profile aperture is active.
        current_aperture = None
        for line in content.splitlines():
            line = line.strip()
            # Aperture selection: D10*, D11*, D14*, etc.
            aperture_sel = re.match(r'^D(\d+)\*$', line)
            if aperture_sel:
                current_aperture = aperture_sel.group(1)
                continue
            # Only collect coords when Profile aperture is active
            if current_aperture == profile_aperture:
                coord_match = re.match(r'X(-?\d+)Y(-?\d+)D0[12]\*?$', line)
                if coord_match:
                    coords.append((coord_match.group(1), coord_match.group(2)))
    
    if not coords:
        # Fallback: use D01/D02 draw commands but skip tiny text-like movements.
        # Group by aperture sections and pick the one that draws the largest outline.
        print("  No Profile aperture found, using largest draw-command outline")
        coords = re.findall(r'X(-?\d+)Y(-?\d+)D0[12]', content)
        if not coords:
            return None
    
    if not coords:
        return None
    
    # Convert to mm (Gerber 4.6 format: value / 1e6)
    # NOTE: Gerber files negate Y coordinates relative to KiCad's coordinate system.
    # We negate Y back so the outline matches the KiCad component coordinates used
    # throughout the rest of the pipeline (mesh generator, visualization).
    points = [(int(x) / 1e6, -int(y) / 1e6) for x, y in coords]
    
    min_x = min(p[0] for p in points)
    max_x = max(p[0] for p in points)
    min_y = min(p[1] for p in points)
    max_y = max(p[1] for p in points)
    
    outline = {
        "min_x": min_x,
        "max_x": max_x,
        "min_y": min_y,
        "max_y": max_y,
        "width": max_x - min_x,
        "height": abs(max_y - min_y)
    }
    print(f"  Parsed outline: {outline['width']:.2f} x {outline['height']:.2f} mm")
    print(f"  Outline coords: X[{min_x:.2f}, {max_x:.2f}], Y[{min_y:.2f}, {max_y:.2f}]")
    return outline

def parse_kicad_components(pcb_file):
    """Parse components with accurate pad shapes from KiCad PCB file."""
    with open(pcb_file, 'r') as f:
        content = f.read()
    
    components = []
    footprints = content.split("(footprint ")
    
    for fp in footprints[1:]:
        # Get footprint name
        fp_match = re.match(r'"([^"]+)"', fp)
        if not fp_match:
            continue
        fp_name = fp_match.group(1)
        
        # Get position and rotation
        at_match = re.search(r'\(at\s+([\d.-]+)\s+([\d.-]+)(?:\s+([\d.-]+))?\)', fp)
        if not at_match:
            continue
        x, y = float(at_match.group(1)), float(at_match.group(2))
        rotation = float(at_match.group(3)) if at_match.group(3) else 0
        
        # Get reference designator
        ref_match = re.search(r'\(property\s+"Reference"\s+"([^"]+)"', fp)
        if not ref_match:
             # Fallback for older KiCad format or different save style
             ref_match = re.search(r'\(fp_text\s+reference\s+"([^"]+)"', fp)
             
        if not ref_match:
            continue
        ref = ref_match.group(1)
        
        # Parse all pads in this footprint
        pads = []
        pad_pattern = r'\(pad\s+"(\d+)"\s+(\w+)\s+(\w+)[^)]*\(at\s+([\d.-]+)\s+([\d.-]+)[^)]*\)[^)]*\(size\s+([\d.-]+)\s+([\d.-]+)\)'
        for pad_match in re.finditer(pad_pattern, fp):
            pads.append({
                "num": pad_match.group(1),
                "type": pad_match.group(2),
                "shape": pad_match.group(3),
                "x": float(pad_match.group(4)),
                "y": float(pad_match.group(5)),
                "width": float(pad_match.group(6)),
                "height": float(pad_match.group(7))
            })
        
        # Calculate component bounding box from pads
        if pads:
            rot_rad = math.radians(rotation)
            min_x_p = min_y_p = float('inf')
            max_x_p = max_y_p = float('-inf')
            
            for pad in pads:
                px, py = pad["x"], pad["y"]
                if rotation != 0:
                    px = pad["x"] * math.cos(rot_rad) - pad["y"] * math.sin(rot_rad)
                    py = pad["x"] * math.sin(rot_rad) + pad["y"] * math.cos(rot_rad)
                hw, hh = pad["width"]/2, pad["height"]/2
                if abs(rotation) == 90 or abs(rotation) == 270:
                    hw, hh = hh, hw
                min_x_p = min(min_x_p, px - hw)
                max_x_p = max(max_x_p, px + hw)
                min_y_p = min(min_y_p, py - hh)
                max_y_p = max(max_y_p, py + hh)
            
            comp_width = max_x_p - min_x_p + 0.2
            comp_height = max_y_p - min_y_p + 0.2
        else:
            comp_width = comp_height = 2.0
        
        components.append({
            "ref": ref,
            "type": fp_name,
            "x": x,
            "y": y,
            "rotation": rotation,
            "width": comp_width,
            "height": comp_height,
            "pads": pads
        })
    
    return components

def parse_kicad_stackup(pcb_file):
    """Parse stackup directly from KiCad PCB file if no .gbrjob is available."""
    with open(pcb_file, 'r') as f:
        content = f.read()
    
    thickness_match = re.search(r'\(thickness\s+([\d.]+)\)', content)
    thickness = float(thickness_match.group(1)) if thickness_match else 1.6
    
    layers = re.findall(r'\((\d+)\s+"([^"]+)"\s+(signal|power|mixed|user)', content)
    copper_layers = [l for l in layers if l[2] in ['signal', 'power', 'mixed']]
    
    num_copper = len(copper_layers)
    if num_copper < 2:
        num_copper = 2
    
    copper_thickness = 0.035
    dielectric_thickness = (thickness - num_copper * copper_thickness) / (num_copper - 1)
    
    stackup = []
    z = 0
    for i, (lid, name, ltype) in enumerate(copper_layers):
        stackup.append({
            "name": name,
            "type": "Copper",
            "thickness": copper_thickness,
            "z_bottom": z,
            "z_top": z + copper_thickness,
            "material": "Copper"
        })
        z += copper_thickness
        if i < len(copper_layers) - 1:
            stackup.append({
                "name": f"{name}/next",
                "type": "Dielectric",
                "thickness": dielectric_thickness,
                "z_bottom": z,
                "z_top": z + dielectric_thickness,
                "material": "FR4"
            })
            z += dielectric_thickness
            
    return stackup, thickness

def run(pcb_file_path, output_path=None):
    pcb_file = Path(pcb_file_path)
    base_path = pcb_file.parent
    
    # Try to find job file
    job_file = base_path / "gerbers" / f"{pcb_file.stem}-job.gbrjob"
    if not job_file.exists():
            # Try generic match
            candidates = list(base_path.glob("**/*-job.gbrjob"))
            if candidates:
                job_file = candidates[0]

    # Try to find Outline file
    gerber_outline = None
    candidates = list(base_path.glob("**/*Edge_Cuts.gm1"))
    if candidates:
        gerber_outline = candidates[0]
    
    print(f"Parsing PCB: {pcb_file}")
    
    # Stackup
    if job_file and job_file.exists():
        print(f"Using Job File: {job_file}")
        stackup = parse_gbrjob(job_file)
    else:
        print("Parsing stackup from PCB file...")
        stackup, _ = parse_kicad_stackup(pcb_file)
        
    # Components
    components = parse_kicad_components(pcb_file)
    
    # Outline
    outline = None
    if gerber_outline and gerber_outline.exists():
        print(f"Using Outline Gerber: {gerber_outline}")
        outline = parse_gerber_outline(gerber_outline)
        
        # Validate: outline should reasonably contain the components
        if outline and components:
            comp_xs = [c['x'] for c in components]
            comp_ys = [c['y'] for c in components]
            comp_w = max(comp_xs) - min(comp_xs)
            comp_h = max(comp_ys) - min(comp_ys)
            comp_area = max(comp_w * comp_h, 1.0)  # avoid div-by-zero
            outline_area = outline['width'] * outline['height']
            
            if outline_area > 10 * comp_area:
                print(f"[WARN] Gerber outline ({outline['width']:.1f}x{outline['height']:.1f}mm) "
                      f"is >10x component area ({comp_w:.1f}x{comp_h:.1f}mm). "
                      f"Falling back to component bounds.")
                outline = None  # triggers component-based fallback below
    
    if outline is None:
        print("Using component bounds for outline")
        # Fallback logic
        if components:
            xs = [c['x'] for c in components]
            ys = [c['y'] for c in components]
            margin = 5
            outline = {
                "min_x": min(xs) - margin,
                "max_x": max(xs) + margin,
                "min_y": min(ys) - margin,
                "max_y": max(ys) + margin,
                "width": max(xs) - min(xs) + 2*margin,
                "height": max(ys) - min(ys) + 2*margin
            }
        else:
            outline = {"width": 50, "height": 50, "min_x": 0, "max_x": 50, "min_y": 0, "max_y": 50}
    
    output_data = {
        "stackup": stackup,
        "outline": outline,
        "components": components
    }
    
    if output_path:
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"Geometry saved to {output_path}")
        
    return output_data

def run_with_gerber_gen(pcb_file_path, output_path=None, gerber_output_dir=None):
    """
    Generate Gerbers first, then extract geometry using those files.
    
    Args:
        pcb_file_path: Path to .kicad_pcb file
        output_path: Path for output JSON (default: pcb_geometry.json)
        gerber_output_dir: Directory for generated Gerbers (default: generated-gerbers/)
    """
    try:
        from .generate_gerbers import generate_gerbers
    except ImportError:
        # Fallback for standalone execution
        import sys
        sys.path.append(str(Path(__file__).parent))
        from generate_gerbers import generate_gerbers
    
    pcb_file = Path(pcb_file_path).resolve()
    
    if gerber_output_dir is None:
        gerber_output_dir = pcb_file.parent / "generated-gerbers"
    
    print("="*60)
    print("Step 1: Generating Gerber files")
    print("="*60)
    
    gerber_result = generate_gerbers(pcb_file, gerber_output_dir)
    
    print("\n" + "="*60)
    print("Step 2: Extracting PCB geometry")
    print("="*60)
    
    if output_path is None:
        output_path = pcb_file.parent / "pcb_geometry.json"
    
    geometry_data = run(pcb_file_path, output_path)
    
    print("\n" + "="*60)
    print("Complete!")
    print("="*60)
    print(f"  Gerbers: {gerber_result['output_dir']}")
    print(f"  Geometry: {output_path}")
    
    return geometry_data


def generate_component_list(geometry_json_path, output_path=None, prefix_filter=None):
    """
    Generate a simple JSON list of component reference designators from pcb_geometry.json.
    
    Args:
        geometry_json_path: Path to pcb_geometry.json file
        output_path: Path for output JSON (default: component_list.json in same directory)
        prefix_filter: Optional prefix to filter components (e.g., 'U' for ICs only)
    
    Returns:
        List of component reference designators
    """
    geometry_file = Path(geometry_json_path)
    
    if not geometry_file.exists():
        raise FileNotFoundError(f"Geometry file not found: {geometry_json_path}")
    
    with open(geometry_file, 'r') as f:
        geometry_data = json.load(f)
    
    components = geometry_data.get("components", [])
    
    # Extract reference designators
    refs = [comp["ref"] for comp in components if "ref" in comp]
    
    # Apply prefix filter if specified
    if prefix_filter:
        refs = [ref for ref in refs if ref.startswith(prefix_filter)]
    
    # Sort naturally (U1, U2, ..., U10, U11)
    def natural_sort_key(s):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)]
    
    refs = sorted(refs, key=natural_sort_key)
    
    if output_path is None:
        output_path = geometry_file.parent / "component_list.json"
    
    with open(output_path, 'w') as f:
        json.dump(refs, f, indent=4)
    
    print(f"Component list saved to {output_path}")
    print(f"  Total components: {len(refs)}")
    
    return refs
