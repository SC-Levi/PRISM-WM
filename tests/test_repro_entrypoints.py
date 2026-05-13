from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_readme_documents_three_reproducible_entrypoints():
    readme = read("README.md")

    expected = {
        "DiffRL / dFlex": "backends/pwm/scripts/train_dflex.py",
        "DMControl": "core/train.py",
        "HumanoidBench": "scripts/train_humanoidbench.sh",
    }
    for label, entrypoint in expected.items():
        assert label in readme
        assert entrypoint in readme

    assert "use_moe=true" in readme
    assert "alg.world_model_config.use_moe=true" in readme
    assert "PWM backend entrypoint: `backends/pwm/scripts/train_dflex.py`" in readme


def test_dflex_placeholder_delegates_to_pwm_entrypoint():
    wrapper = read("core/train_dflex.py")

    assert "backends/pwm/scripts/train_dflex.py" in wrapper
    assert "backends" in wrapper
    assert "pwm" in wrapper
    assert "src" in wrapper
    assert "sys.path.insert" in wrapper
    assert "runpy.run_path" in wrapper
    assert "alg.world_model_config.use_moe=true" in wrapper
    assert "sys.argv[0]" in wrapper


def test_dmcontrol_entrypoint_has_local_runtime_files():
    config_text = read("core/config.yaml")
    dmcontrol_env = read("core/envs/dmcontrol.py")
    common_init = read("core/common/__init__.py")
    math_module = read("core/common/math.py")
    mixture_layers = read("core/common/mixture_layers.py")

    assert "task:" in config_text
    assert "model_size:" in config_text
    assert "suite.load" in dmcontrol_env
    assert "not implemented" not in dmcontrol_env.lower()
    assert "MODEL_SIZE" in common_init
    assert "TASK_SET" in common_init
    assert "lambda_returns" in math_module
    assert "InputLayer" in mixture_layers
    assert "ParallelLayer" in mixture_layers
    assert "OrthogonalLayer1D" in mixture_layers


def test_humanoid_env_can_discover_local_humanoid_bench_source():
    text = read("core/envs/humanoid.py")
    assert "HUMANOID_BENCH_SRC" in text
    assert "sys.path.insert" in text
    assert "carlosferrazza/humanoid-bench" in text or "humanoid_bench is not installed" in text


def test_readme_documents_wrapper_scripts():
    readme = read("README.md")
    assert "bash scripts/train_humanoidbench.sh" in readme
    assert "core/train_dflex.py" in readme
    assert "pip install -r requirements/base.txt" in readme
    assert "pip install -r requirements/diffrl.txt" in readme
    assert "pip install -r requirements/humanoidbench.txt" in readme
    assert "PYTHONPATH=backends/pwm/src" in readme
    assert "jax[cuda12]==0.4.28" in readme


def test_chinese_readme_exists_and_mentions_core_layout():
    readme_cn = read("README_CN.md")
    assert "core" in readme_cn
    assert "backends/pwm" in readme_cn
    assert "scripts/train_dmcontrol.sh" in readme_cn
    assert "scripts/train_diffrl.sh" in readme_cn
    assert "scripts/train_humanoidbench.sh" in readme_cn
    assert "@article{li2025prismatic" in readme_cn
    assert "github.com/carlosferrazza/humanoid-bench" in readme_cn
    assert "github.com/google-deepmind/dm_control" in readme_cn
    assert "Task_Gallery.pdf" in readme_cn
    assert "task_gallery.png" in readme_cn


def test_readmes_embed_task_gallery_preview():
    readme = read("README.md")
    readme_cn = read("README_CN.md")
    for text in [readme, readme_cn]:
        assert "assets/Task_Gallery.pdf" in text
        assert "assets/task_gallery.png" in text
        assert "assets/pipeline.png" in text
        assert "assets/DIFFRL.png" not in text
        assert "assets/Humanoid-bench.png" not in text
        assert "pa_draw" not in text


def test_readmes_use_official_release_style():
    readme = read("README.md")
    readme_cn = read("README_CN.md")
    banned = [
        "Current Cleanup Boundary",
        "Current practical rule",
        "simple usage rule",
        "on this machine",
        "当前整理边界",
        "简单使用规则",
        "当前机器",
    ]
    for text in [readme, readme_cn]:
        for phrase in banned:
            assert phrase not in text


def test_docs_and_runtime_files_do_not_embed_personal_paths():
    targets = [
        "README.md",
        "README_CN.md",
        "scripts/train_humanoidbench.sh",
        "core/config.yaml",
        "backends/pwm/scripts/cfg/config.yaml",
    ]
    for path in targets:
        text = read(path)
        assert "/home/levi" not in text
        assert "levi1024" not in text


def test_prism_wm_script_wrappers_delegate_to_real_scripts():
    expected_targets = {
        "scripts/run_humanoid.sh": "../legacy/humanoidbench/run_humanoid.sh",
        "scripts/run_boya.sh": "../legacy/humanoidbench/prismatic/run_boya.sh",
        "scripts/run_maniskill.sh": "../legacy/humanoidbench/prismatic/run_maniskill.sh",
        "scripts/run_myo.sh": "../legacy/humanoidbench/prismatic/run_myo.sh",
        "scripts/ok.sh": "../legacy/humanoidbench/prismatic/ok.sh",
    }

    for wrapper_path, target in expected_targets.items():
        wrapper = read(wrapper_path)
        assert target in wrapper
        assert 'exec bash "$target" "$@"' in wrapper


def test_unified_train_scripts_exist():
    expected = {
        "scripts/train_dmcontrol.sh": "core/train.py",
        "scripts/train_diffrl.sh": "core/train_dflex.py",
        "scripts/train_humanoidbench.sh": "core/train.py",
    }
    for path, target in expected.items():
        text = read(path)
        assert target in text
    assert "backends/pwm/src" in read("scripts/train_diffrl.sh")
    assert "conda activate pwm" in read("scripts/train_diffrl.sh")
    assert "conda activate prismatic_unified" in read("scripts/train_dmcontrol.sh")
    assert "conda activate prismatic_unified" in read("scripts/train_humanoidbench.sh")


def test_legacy_train_entrypoints_delegate_to_canonical_prismatic():
    expected_targets = {
        "legacy/prismatic_model/prismatic/train.py": "core/train.py",
        "legacy/humanoidbench/prismatic/train.py": "core/train.py",
        "legacy/prismatic_model/prismatic/train_dflex.py": "core/train_dflex.py",
        "legacy/humanoidbench/prismatic/evaluate.py": "core/evaluate.py",
    }
    for wrapper_path, target in expected_targets.items():
        text = read(wrapper_path)
        assert "runpy.run_path" in text
        assert Path(target).name in text
        assert "runpy.run_path" in text


def test_humanoid_script_runs_from_existing_prismatic_directory():
    script = read("scripts/run_humanoid.sh")

    assert "../legacy/humanoidbench/run_humanoid.sh" in script
    legacy = read("legacy/humanoidbench/run_humanoid.sh")
    assert "../scripts/run_humanoid.sh" in legacy
    assert 'exec bash "$target" "$@"' in script
    assert 'exec bash "$target" "$@"' in legacy


def test_prismatic_model_script_wrappers_delegate_to_boya_scripts():
    expected_targets = {
        "legacy/prismatic_model/script/run_humanoid.sh": "../../scripts/run_humanoid.sh",
        "legacy/prismatic_model/script/run_boya.sh": "../../scripts/run_boya.sh",
        "legacy/prismatic_model/script/run_maniskill.sh": "../../scripts/run_maniskill.sh",
        "legacy/prismatic_model/script/run_myo.sh": "../../scripts/run_myo.sh",
        "legacy/prismatic_model/script/ok.sh": "../../scripts/ok.sh",
    }

    for wrapper_path, target in expected_targets.items():
        wrapper = read(wrapper_path)
        assert target in wrapper
        assert 'exec bash "$target" "$@"' in wrapper


def test_humanoidbench_force_step_is_optional_in_config():
    config_text = read("core/config.yaml")
    assert "force_step: null" in config_text
    assert "force_step: ???" not in config_text


def test_unified_environment_file_captures_cross_suite_dependencies():
    env_text = read("env/unified.yml")

    assert "name: prismatic_unified" in env_text
    assert "python=3.11" in env_text
    assert "pytorch=2.3.1" in env_text
    assert "hydra-core==1.3.2" in env_text
    assert "dm-control==1.0.20" in env_text
    assert "gymnasium==0.29.1" in env_text
    assert "h5py==3.14.0" in env_text
    assert "jax[cuda12]==0.4.28" in env_text
    assert "flax==0.8.5" in env_text
    assert "optax==0.2.2" in env_text
    assert "distrax==0.1.5" in env_text
    assert "git+https://github.com/imgeorgiev/DiffRL.git/#subdirectory=dflex" in env_text


def test_unified_requirements_file_exists():
    req_text = read("requirements/unified.txt")
    assert "-r base.txt" in req_text
    assert "-r diffrl.txt" in req_text
    assert "-r humanoidbench.txt" in req_text


def test_split_requirements_files_exist():
    checks = {
        "requirements/base.txt": ["torch==2.3.1", "hydra-core==1.3.2", "dm-control==1.0.20"],
        "requirements/diffrl.txt": ["-r base.txt", "git+https://github.com/imgeorgiev/DiffRL.git/#subdirectory=dflex"],
        "requirements/humanoidbench.txt": ["-r base.txt", "jax[cuda12]==0.4.28", "flax==0.8.5"],
    }
    for path, snippets in checks.items():
        text = read(path)
        for snippet in snippets:
            assert snippet in text


def test_suite_specific_environment_files_exist():
    expected = {
        "env/dmcontrol.yml": ["name: prismatic_dmcontrol", "dm-control==1.0.20"],
        "env/diffrl.yml": ["name: prismatic_diffrl", "git+https://github.com/imgeorgiev/DiffRL.git/#subdirectory=dflex"],
        "env/humanoidbench.yml": ["name: prismatic_humanoidbench", "jax[cuda12]==0.4.28"],
    }
    for path, snippets in expected.items():
        text = read(path)
        for snippet in snippets:
            assert snippet in text


def test_prism_wm_outer_layout_exists():
    expected_dirs = [
        "env",
        "scripts",
        "assets",
        "config",
        "docs",
        "backends",
        "legacy",
    ]
    for path in expected_dirs:
        assert (ROOT / path).is_dir()


def test_readme_assets_are_kept_in_prism_wm_assets():
    expected = [
        "assets/pipeline.pdf",
        "assets/pipeline.png",
        "assets/Task_Gallery.pdf",
        "assets/task_gallery.png",
    ]
    for path in expected:
        assert (ROOT / path).is_file()
    removed = [
        "assets/DIFFRL.pdf",
        "assets/DIFFRL.png",
        "assets/Humanoid-bench.pdf",
        "assets/Humanoid-bench.png",
    ]
    for path in removed:
        assert not (ROOT / path).exists()


def test_root_repo_keeps_only_top_level_entry_files():
    assert (ROOT / "README.md").is_file()
    assert (ROOT / "LICENSE").is_file()
    assert (ROOT / "tests").is_dir()


def test_prism_wm_canonical_codebases_remain():
    expected_dirs = [
        "core",
        "backends/pwm/src/pwm",
    ]
    for path in expected_dirs:
        assert (ROOT / path).is_dir()


def test_prism_wm_canonical_prismatic_has_humanoid_and_director_support():
    train_text = read("core/train.py")
    config_text = read("core/config.yaml")
    evaluate_text = read("core/evaluate.py")

    assert "DirectorTrainer" in train_text
    assert "force_step: null" in config_text
    assert "manager:" in config_text
    assert "goal_vae:" in config_text
    assert "def evaluate" in evaluate_text


def test_duplicate_supplementary_code_tree_is_removed():
    assert not (ROOT / "Supplementary Material/prismatic_model_code").exists()
    assert not (ROOT / "Supplementary Material").exists()
    assert not (ROOT / "pa_draw").exists()


def test_legacy_prismatic_top_level_duplicate_modules_are_removed():
    removed = [
        "legacy/prismatic_model/prismatic/Prismatic_model.py",
        "legacy/prismatic_model/prismatic/tdmpc_agent.py",
        "legacy/prismatic_model/prismatic/__init__.py",
        "legacy/humanoidbench/prismatic/Prismatic_model.py",
        "legacy/humanoidbench/prismatic/tdmpc_agent.py",
        "legacy/humanoidbench/prismatic/__init__.py",
        "legacy/humanoidbench/prismatic/run_boya.sh",
        "legacy/humanoidbench/prismatic/run_maniskill.sh",
        "legacy/humanoidbench/prismatic/run_myo.sh",
        "legacy/humanoidbench/prismatic/ok.sh",
    ]
    for path in removed:
        assert not (ROOT / path).exists()


def test_prismatic_model_legacy_top_level_is_now_minimal():
    remaining = {
        p.name
        for p in (ROOT / "legacy/prismatic_model/prismatic").iterdir()
        if p.is_file()
    }
    assert remaining == {"config.yaml", "train.py", "train_dflex.py"}


def test_old_root_codebase_directories_are_gone():
    removed_dirs = [
        "prismatic",
        "prismatic_model",
        "boya_tdmpc2-main",
        "PWM",
    ]
    for path in removed_dirs:
        assert not (ROOT / path).exists()
