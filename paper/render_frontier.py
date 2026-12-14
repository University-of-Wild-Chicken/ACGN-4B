"""Keep the frontier reproduction command in the archived evidence usable."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    script = Path(__file__).resolve().parents[1] / "replication/historical-paper/render_frontier.py"
    run_path(str(script), run_name="__main__")
