"""Make the scripts in ../code importable (the folder name 'code' clashes
with a Python standard-library module, so we add it to sys.path instead)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "code"))
