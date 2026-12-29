"""Standalone YouTube channel discovery, vetting, and review tool."""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = PACKAGE_DIR.parent

__all__ = ["PACKAGE_DIR", "WORKSPACE_DIR"]
