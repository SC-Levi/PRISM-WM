import runpy
import sys
from pathlib import Path


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    target = repo_root / "core" / "train_dflex.py"
    if not target.is_file():
        raise FileNotFoundError(f"Expected canonical DiffRL forwarding entrypoint at {target}")

    sys.argv[0] = str(target)
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
