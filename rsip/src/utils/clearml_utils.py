from contextlib import contextmanager
from pathlib import Path
from tempfile import mkdtemp
from typing import Iterator
import re
import shutil

from clearml import Task


@contextmanager
def download_experiment_artifacts_to_tempdir(
    experiment_name: str,
    project_name: str = "Segmentation",
    allow_archived: bool = False,
) -> Iterator[Path]:
    """Download ClearML experiment artifacts into a temporary directory.

    The newest matching task is selected when multiple tasks share the same
    name. Artifacts are copied (or unpacked) into subdirectories named after
    the artifact keys for a predictable layout. The temporary directory is
    cleaned up automatically when the context exits.
    """
    tasks = Task.get_tasks(
        project_name=project_name,
        task_name=f"^{re.escape(experiment_name)}$",
        allow_archived=allow_archived,
    )

    if not tasks:
        raise FileNotFoundError(
            f"No ClearML experiment named '{experiment_name}' in project '{project_name}'."
        )

    task = tasks[0]

    tempdir = Path(mkdtemp(prefix="clearml_artifacts_"))
    try:
        for artifact_name, artifact in task.artifacts.items():
            local_path = artifact.get_local_copy(extract_archive=True)
            if not local_path:
                continue
            artifact_url = getattr(artifact, "url", None) or getattr(
                artifact, "_url", None) or ""
            _materialize_artifact(Path(local_path), tempdir,
                                  artifact_name, artifact_url)

        yield tempdir
    finally:
        shutil.rmtree(tempdir, ignore_errors=True)


def _materialize_artifact(src: Path, dst_root: Path, artifact_name: str, artifact_url: str) -> Path:
    """Place an artifact into the destination directory.

    Directories are copied as-is. Archive files are unpacked into a directory
    named after the artifact. Regular files are copied into that directory.
    """
    target_path = dst_root / \
        _path_from_url(artifact_url, fallback=artifact_name)

    if src.is_dir():
        shutil.copytree(src, target_path, dirs_exist_ok=True)
        return target_path

    target_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        shutil.unpack_archive(str(src), str(target_path.parent))
        return target_path.parent
    except (shutil.ReadError, ValueError):
        shutil.copy2(src, target_path)
        return target_path


def _path_from_url(url: str, fallback: str) -> Path:
    """Derive destination path from artifact URL to preserve structure and names."""
    if not url:
        return Path(fallback)

    marker = "/artifacts/"
    if marker in url:
        rel = url.split(marker, 1)[1]
    else:
        rel = url

    rel = rel.lstrip("/")
    rel = rel or fallback
    return Path(rel)
