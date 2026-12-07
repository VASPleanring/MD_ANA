"""Allow running `python -m md_ana` directly."""
import sys
from .cli import main

if __name__ == "__main__":
    sys.exit(main())
