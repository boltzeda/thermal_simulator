
"""
SIF Parser for Elmer Solver Input Files.
Reads text-based .sif format and converts to dictionary structure.
"""

import re

class SifParser:
    def parse(self, filepath):
        """
        Parses an Elmer .sif file into a structured dictionary.
        Returns:
            dict: Structured configuration
        """
        with open(filepath, 'r') as f:
            lines = f.readlines()
            
        config = {
            "Header": {},
            "Simulation": {},
            "Constants": {},
            "Bodies": {},
            "Materials": {},
            "BodyForces": {},
            "Equations": {},
            "Solvers": {},
            "Boundaries": {},
            "InitialConditions": {}
        }
        
        current_section = None
        current_id = None
        current_data = {}
        
        # Regex patterns
        section_start_pat = re.compile(r'^\s*(\w+)(?:\s+(\d+))?\s*$') # e.g., "Material 1" or "Simulation"
        key_val_pat = re.compile(r'^\s*(.*?)\s*=\s*(.*)\s*$') # Key = Value
        
        for line in lines:
            line = line.split('!')[0].strip() # Remove comments
            if not line:
                continue
                
            if line.lower() == "end":
                # Save current section
                if current_section:
                    self._store_section(config, current_section, current_id, current_data)
                current_section = None
                current_data = {}
                continue
                
            # Check for Key = Value
            kv_match = key_val_pat.match(line)
            if kv_match:
                key = kv_match.group(1).strip()
                val = self._parse_value(kv_match.group(2).strip())
                current_data[key] = val
                continue
                
            # Check for Section Start
            sec_match = section_start_pat.match(line)
            if sec_match:
                # If we were strictly inside another section without END, simple parser might fail
                # Elmer SIF is structural. We assume strictly formatted blocks ending with End.
                
                name = sec_match.group(1)
                idx = sec_match.group(2)
                
                current_section = name
                current_id = int(idx) if idx else None
                current_data = {}
                continue
                
        return config

    def _store_section(self, config, name, idx, data):
        """Store parsed section into main config dict with standardized keys"""
        name_lower = name.lower()
        
        if name_lower == "simulation":
            config["Simulation"] = data
        elif name_lower == "constants":
            config["Constants"] = data
        elif name_lower == "header":
            config["Header"] = data
        
        # Indexed sections
        elif name_lower == "material":
            config["Materials"][idx] = data
        elif name_lower == "body":
            config["Bodies"][idx] = data
        elif name_lower == "equation":
            config["Equations"][idx] = data
        elif name_lower == "solver":
            config["Solvers"][idx] = data
        elif "boundary" in name_lower: # Boundary Condition 1
            config["Boundaries"][idx] = data
        elif "force" in name_lower: # Body Force 1
            config["BodyForces"][idx] = data
        elif "initial" in name_lower: # Initial Condition 1
            config["InitialConditions"][idx] = data
            
    def _parse_value(self, val_str):
        """Convert string values to int/float/bool/string"""
        # Remove quotes
        if val_str.startswith('"') and val_str.endswith('"'):
            return val_str[1:-1]
            
        # Boolean
        if val_str.lower() == "true": return True
        if val_str.lower() == "false": return False
        
        # Arrays (simple integer lists like "1 2 3")
        # Logic: if strictly space separated numbers
        if ' ' in val_str:
            parts = val_str.split()
            try:
                nums = [int(p) for p in parts]
                return nums
            except:
                pass # Not an integer array
                
        # Numbers
        try:
            if '.' in val_str or 'e' in val_str.lower():
                return float(val_str)
            else:
                return int(val_str)
        except:
            return val_str
