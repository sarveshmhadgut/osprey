"""Preview or remove ignored local runtime artifacts safely."""

import argparse
import shutil
import sys
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import AppPaths, get_app_paths

WORKFLOW_VIEWER_FILENAME: str = "workflow_viewer.pkl"


def _is_protected_name(name: str) -> bool:
    """Return True for secret env files and directory skeleton markers."""
    return name == ".gitkeep" or name == ".env" or name.startswith(".env.")


def _collect_matching_files(directory: Path, pattern: str) -> list[Path]:
    """Collect direct, non-symlink regular files matching `pattern` strictly inside `directory`."""
    if not directory.exists() or not directory.is_dir():
        return []
    base_dirpath: Path = directory.resolve()
    targets: list[Path] = []
    for candidate in sorted(directory.glob(pattern)):
        if _is_protected_name(candidate.name) or candidate.is_symlink():
            continue
        try:
            resolved_candidate: Path = candidate.resolve()
            if not resolved_candidate.is_relative_to(base_dirpath) or resolved_candidate == base_dirpath:
                continue
            if not resolved_candidate.is_file():
                continue
        except OSError, RuntimeError:
            continue
        targets.append(candidate)
    return targets


def _collect_chroma_entries(persist_dirpath: Path) -> list[Path]:
    """Collect direct non-symlink files and subdirectories inside the local ChromaDB directory."""
    if not persist_dirpath.exists() or not persist_dirpath.is_dir():
        return []
    base_dirpath: Path = persist_dirpath.resolve()
    entries: list[Path] = []
    for candidate in sorted(persist_dirpath.iterdir()):
        if _is_protected_name(candidate.name) or candidate.is_symlink():
            continue
        try:
            resolved_candidate: Path = candidate.resolve()
            if not resolved_candidate.is_relative_to(base_dirpath) or resolved_candidate == base_dirpath:
                continue
            if not (resolved_candidate.is_file() or resolved_candidate.is_dir()):
                continue
        except OSError, RuntimeError:
            continue
        entries.append(candidate)
    return entries


def _compute_entry_size(entry: Path) -> int:
    """Return byte size of a file or non-symlink files contained inside a directory."""
    try:
        if entry.is_symlink():
            return 0
        if entry.is_file():
            return entry.stat().st_size
        if entry.is_dir():
            total_bytes: int = 0
            for nested in entry.rglob("*"):
                if nested.is_symlink():
                    continue
                try:
                    if nested.is_file():
                        total_bytes += nested.stat().st_size
                except OSError:
                    continue
            return total_bytes
    except OSError:
        return 0
    return 0


def _format_size(byte_count: int) -> str:
    """Format a byte count into a compact human-readable string."""
    size: float = float(byte_count)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{int(size)} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{byte_count} B"


def _is_contained_dir(directory: Path, root_dirpath: Path) -> bool:
    """Return True if `directory` is a non-symlink directory resolving strictly inside `root_dirpath`."""
    if directory.is_symlink():
        return False
    try:
        resolved_dir: Path = directory.resolve()
        return resolved_dir.is_dir() and resolved_dir != root_dirpath and resolved_dir.is_relative_to(root_dirpath)
    except OSError, RuntimeError:
        return False


def collect_cleanup_targets(
    app_paths: AppPaths | None = None,
    *,
    include_chroma: bool = False,
    scratch_dir: Path | None = None,
) -> list[Path]:
    """Return validated cleanup target paths without deleting anything."""
    paths: AppPaths = app_paths if app_paths is not None else get_app_paths()
    resolved_root: Path = paths.root.resolve()
    logs_dirpath: Path = paths.root / "logs"

    targets: list[Path] = []
    if _is_contained_dir(logs_dirpath, resolved_root):
        targets.extend(_collect_matching_files(logs_dirpath, "*.log"))
    if _is_contained_dir(paths.artifacts_dirpath, resolved_root):
        targets.extend(_collect_matching_files(paths.artifacts_dirpath, "*.jsonl"))

    viewer_pickle: Path = paths.workflows_dirpath / WORKFLOW_VIEWER_FILENAME
    if _is_contained_dir(paths.workflows_dirpath, resolved_root) and viewer_pickle.exists() and not viewer_pickle.is_symlink():
        try:
            resolved_workflows: Path = paths.workflows_dirpath.resolve()
            resolved_pickle: Path = viewer_pickle.resolve()
            if resolved_pickle.is_relative_to(resolved_workflows) and resolved_pickle.is_file():
                targets.append(viewer_pickle)
        except OSError, RuntimeError:
            pass

    if include_chroma and _is_contained_dir(paths.persist_dirpath, resolved_root):
        targets.extend(_collect_chroma_entries(paths.persist_dirpath))

    if scratch_dir is not None:
        if scratch_dir.is_symlink():
            raise ValueError("Scratch directory cannot be a symlink.")
        try:
            resolved_scratch: Path = scratch_dir.resolve()
        except (OSError, RuntimeError) as resolve_error:
            raise ValueError(f"Scratch directory could not be resolved (error_type={type(resolve_error).__name__}).") from resolve_error
        if not resolved_scratch.exists() or not resolved_scratch.is_dir():
            raise ValueError("Scratch directory does not exist or is not a directory.")
        if resolved_scratch == resolved_scratch.parent:
            raise ValueError("Scratch directory cannot be the filesystem root.")
        if resolved_scratch.is_relative_to(resolved_root):
            raise ValueError("Scratch directory must be outside the repository root.")
        if resolved_root.is_relative_to(resolved_scratch):
            raise ValueError("Scratch directory cannot be an ancestor of the repository root.")
        targets.extend(_collect_matching_files(resolved_scratch, "*.txt"))

    return targets


def _display_label(target: Path, root_dirpath: Path) -> str:
    """Format repo-local paths relative to `root_dirpath`, otherwise return the absolute path."""
    try:
        return target.resolve().relative_to(root_dirpath.resolve()).as_posix()
    except OSError, ValueError, RuntimeError:
        return str(target)


def remove_targets(targets: list[Path]) -> tuple[int, int]:
    """Delete validated targets and return `(removed_count, failed_count)`."""
    removed_count: int = 0
    failed_count: int = 0
    for target in targets:
        try:
            if target.is_symlink() or _is_protected_name(target.name):
                continue
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink(missing_ok=True)
            removed_count += 1
        except OSError as remove_error:
            print(f"Failed to remove {target.name} (error_type={type(remove_error).__name__})", file=sys.stderr)
            failed_count += 1
    return removed_count, failed_count


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for previewing or deleting ignored local runtime artifacts."""
    parser = argparse.ArgumentParser(description="Preview or delete ignored local runtime artifacts (dry-run by default).")
    parser.add_argument("--apply", action="store_true", help="Delete matched artifacts instead of only previewing them.")
    parser.add_argument(
        "--include-chroma",
        action="store_true",
        help="Also clear contents inside the local ChromaDB persist directory.",
    )
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        default=None,
        help="Optional external scratch directory whose direct *.txt files should be included.",
    )
    parsed_args = parser.parse_args(argv)

    paths: AppPaths = get_app_paths()
    try:
        targets: list[Path] = collect_cleanup_targets(
            app_paths=paths,
            include_chroma=parsed_args.include_chroma,
            scratch_dir=parsed_args.scratch_dir,
        )
    except ValueError as validation_error:
        print(f"Invalid cleanup options: {validation_error}", file=sys.stderr)
        return 1

    if not targets:
        print("No matching local artifacts found.")
        return 0

    target_sizes: list[tuple[Path, int]] = [(target, _compute_entry_size(target)) for target in targets]
    total_bytes: int = sum(entry_size for _, entry_size in target_sizes)
    mode_label: str = "DELETE" if parsed_args.apply else "DRY RUN"
    print(f"{mode_label}: {len(targets)} target(s), {_format_size(total_bytes)}")
    for target, entry_size in target_sizes:
        suffix: str = "/" if target.is_dir() else ""
        print(f"  - {_display_label(target, paths.root)}{suffix} ({_format_size(entry_size)})")

    if not parsed_args.apply:
        print("Re-run with --apply to delete the listed targets.")
        return 0

    removed_count, failed_count = remove_targets(targets)
    print(f"Removed {removed_count} target(s); {failed_count} failure(s).")
    return 1 if failed_count > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__: list[str] = [
    "WORKFLOW_VIEWER_FILENAME",
    "collect_cleanup_targets",
    "main",
    "remove_targets",
]
