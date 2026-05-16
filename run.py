"""
Safetalk.ai — Entry Point
============================
Start the Safetalk.ai API server.

Usage:
    python run.py
"""

import sys
import os

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from server.server import main

if __name__ == "__main__":
    main()
