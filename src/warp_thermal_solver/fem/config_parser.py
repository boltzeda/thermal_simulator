
"""
Configuration Parser Facade.
Unified interface for reading SIF and JSON files.
"""

import os
from .sif_parser import SifParser
from .json_parser import JsonParser

class ConfigParser:
    def parse(self, filepath):
        """
        Auto-detects file format and parses configuration.
        """
        ext = os.path.splitext(filepath)[1].lower()
        
        if ext == '.sif':
            parser = SifParser()
            return parser.parse(filepath)
        elif ext == '.json':
            parser = JsonParser()
            return parser.parse(filepath)
        else:
            raise ValueError(f"Unsupported configuration file format: {ext}")
