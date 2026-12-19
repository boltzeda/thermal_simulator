"""
Centralized Material Properties Library for Warp Thermal Solver.

Contains:
- Thermal conductivity values for common PCB and component materials.
- Fixed convection boundary condition constants.
"""

# =============================================================================
# THERMAL CONDUCTIVITY [W/(m·K)]
# =============================================================================
THERMAL_CONDUCTIVITY = {
    # PCB Substrates
    "FR4": 0.3,
    "FR-4": 0.3,
    "Prepreg": 0.25,
    "Core": 0.3,  # Often FR4 based
    "Dielectric": 0.3,  # Generic fallback for unlabeled dielectrics
    
    # High-Frequency Laminates
    "Rogers 4003C": 0.62,
    "Rogers 4350B": 0.69,
    "Rogers RO4003C": 0.62,
    "Rogers RO4350B": 0.69,
    "Isola 370HR": 0.42,
    "Megtron 6": 0.4,
    
    # Flex/Specialty
    "Polyimide": 0.12,
    "Kapton": 0.12,
    "PTFE": 0.25,
    "Teflon": 0.25,
    
    # Metals
    "Copper": 398.0,
    "Cu": 398.0,
    "Aluminum": 205.0,
    "Al": 205.0,
    "Gold": 315.0,
    "Au": 315.0,
    "Silver": 429.0,
    "Ag": 429.0,
    "Tin": 66.8,
    "Sn": 66.8,
    
    # Solder Alloys
    "Solder": 50.0,  # SnAgCu (SAC305)
    "SnAgCu": 50.0,
    "SAC305": 50.0,
    "SnPb": 50.0,  # Legacy leaded solder
    
    # Component Package Materials
    "EMC": 0.8,  # Epoxy Mold Compound
    "Epoxy": 0.8,
    "Plastic": 0.2,
    "Ceramic": 25.0,  # Alumina (Al2O3)
    "Alumina": 25.0,
    "BT": 0.3,  # BT Resin (used in IC substrates)
    "Silicon": 149.0,  # Die material
    "Si": 149.0,
    
    # Thermal Interface Materials
    "TIM": 3.0,  # Generic thermal paste
    "Thermal Grease": 3.0,
    "Thermal Pad": 1.5,
    
    # Default fallback
    "default": 1.0,
}

# =============================================================================
# FIXED CONVECTION BOUNDARY CONDITIONS
# =============================================================================
CONVECTION_COEFFICIENT = 10.0  # W/(m²·K) - Natural Convection (still air)
DEFAULT_AMBIENT_TEMPERATURE = 298.15  # K (25°C)


def get_conductivity(material_name: str) -> float:
    """
    Look up thermal conductivity for a material name.
    Performs case-insensitive matching with fallback to default.
    
    Args:
        material_name: Material name string from geometry/stackup data.
        
    Returns:
        Thermal conductivity in W/(m·K).
    """
    # Exact match
    if material_name in THERMAL_CONDUCTIVITY:
        return THERMAL_CONDUCTIVITY[material_name]
    
    # Case-insensitive match
    name_lower = material_name.lower()
    for key, value in THERMAL_CONDUCTIVITY.items():
        if key.lower() == name_lower:
            return value
    
    # Partial match (e.g., "FR4 (Core)" -> "FR4")
    for key, value in THERMAL_CONDUCTIVITY.items():
        if key.lower() in name_lower or name_lower in key.lower():
            return value
    
    # Fallback
    print(f"Warning: Unknown material '{material_name}', using default k={THERMAL_CONDUCTIVITY['default']} W/(m·K)")
    return THERMAL_CONDUCTIVITY["default"]
