"""Backward-compatible entry point for ``pip install -e .`` (metadata lives in ``pyproject.toml``)."""

from setuptools import setup

if __name__ == "__main__":
    setup()
