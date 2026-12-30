from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_path(*parts: str) -> Path:
    return REPO_ROOT.joinpath(*parts)


def ensure_exists(path_str: str, description: str) -> Path:
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        candidate = repo_path(path_str)
        if candidate.exists():
            return candidate
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")
    return path
