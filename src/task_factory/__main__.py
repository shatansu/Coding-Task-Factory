"""Module entry point for `python -m task_factory`."""

from __future__ import annotations

import sys

from task_factory.cli import main

if __name__ == "__main__":
    sys.exit(main())
