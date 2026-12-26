"""Allow running via `python -m tensor_xray`."""

from __future__ import annotations

from tensor_xray.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
