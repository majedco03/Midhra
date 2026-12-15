"""Midhra: find and fuse duplicate functions across a codebase."""

from midhra.models import FunctionRecord
from midhra.scanner import Scanner, ScanResult
from midhra.store import FunctionStore

__all__ = ["FunctionRecord", "FunctionStore", "Scanner", "ScanResult"]
__version__ = "0.1.0"
