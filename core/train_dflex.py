import runpy
import sys
from pathlib import Path


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    pwm_src = repo_root / "PRISM-WM" / "backends" / "pwm" / "src"
    target = repo_root / "PRISM-WM" / "backends" / "pwm" / "scripts" / "train_dflex.py"
    if not target.is_file():
        raise FileNotFoundError(
            f"Expected DiffRL entrypoint at {target}. "
            "Use PRISM-WM/backends/pwm/scripts/train_dflex.py directly if you moved files."
        )
    if not pwm_src.is_dir():
        raise FileNotFoundError(f"Expected PWM source directory at {pwm_src}")

    sys.path.insert(0, str(pwm_src))

    if not any(arg.startswith("alg.world_model_config.use_moe=") for arg in sys.argv[1:]):
        sys.argv.append("alg.world_model_config.use_moe=true")
    sys.argv[0] = str(target)
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
