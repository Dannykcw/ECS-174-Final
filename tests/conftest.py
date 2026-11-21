"""Put the repository root on sys.path so tests import src/ and scripts/.

Mirrors how the notebooks import the same modules; the project has no
installable package.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
