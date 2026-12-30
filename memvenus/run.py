"""Entry point: python run.py <build|answer|judge|judge-lightmem|report|inspect|stats> ..."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from memvenus.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
