
"""
JSON Parser for Thermal Simulation Configuration.
Wrapper around standard json loader.
"""

import json

class JsonParser:
    def parse(self, filepath):
        """
        Parses a JSON configuration file.
        Returns:
            dict: Structured configuration (matching SIF parser structure where possible
                  or a clean modern schema)
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
            
        # Optional: Validate schema here
        
        return data
