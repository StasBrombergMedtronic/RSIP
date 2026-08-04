"""Copy annotation files while preserving their directory structure.

Files whose names are excluded, or whose size exceeds the configured limit,
are not copied.  Excluded files are intentionally silent; oversized files are
reported so they can be reviewed.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Sequence


DEFAULT_ANNOTATION_ROOT = Path(r"F:\Lungs\Medtronic\lung_seg\data_nii")
DEFAULT_OUTPUT_ROOT = Path("D:/mdt_ann_backup/jul_26")
DEFAULT_EXCLUDE_FILES = ("CT.nii.gz", "ctvolume", "input_scan.nii.gz")
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Back up annotation files without copying CT volumes or large files."
    )
    parser.add_argument(
        "annotation_root",
        nargs="?",
        type=Path,
        default=DEFAULT_ANNOTATION_ROOT,
        help=f"Source annotation root (default: {DEFAULT_ANNOTATION_ROOT})",
    )
    parser.add_argument(
        "output_root",
        nargs="?",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Backup destination root (default: {DEFAULT_OUTPUT_ROOT})",
    )
    parser.add_argument(
        "--exclude-files",
        nargs="+",
        default=DEFAULT_EXCLUDE_FILES,
        metavar="FILENAME",
        help="File names to skip in every directory (default: CT.nii.gz ctvolume)",
    )
    parser.add_argument(
        "--max-file-size-mb",
        type=float,
        default=MAX_FILE_SIZE_BYTES / 1024**2,
        metavar="MB",
        help="Skip and report files larger than this many MiB (default: 25)",
    )
    return parser.parse_args(argv)


def backup_annotations(
    annotation_root: Path,
    output_root: Path,
    exclude_files: Sequence[str] = DEFAULT_EXCLUDE_FILES,
    max_file_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> tuple[int, int]:
    """Copy eligible files and return ``(copied_count, oversized_count)``."""
    # ``Path.resolve()`` calls Windows' canonical-path API.  That API raises
    # WinError 1005 for some FUSE-mounted/network volumes (including the NAS
    # drive used for annotations), even though normal directory operations on
    # the drive work.  ``absolute()`` makes the paths unambiguous without
    # querying the filesystem or resolving symlinks.
    annotation_root = annotation_root.absolute()
    output_root = output_root.absolute()

    if not annotation_root.is_dir():
        raise NotADirectoryError(f"Annotation root does not exist or is not a directory: {annotation_root}")
    if max_file_size_bytes < 0:
        raise ValueError("Maximum file size must be non-negative")

    excluded_names = set(exclude_files)
    copied_count = 0
    oversized_count = 0

    for source_file in annotation_root.rglob("*"):
        if not source_file.is_file() or source_file.name in excluded_names:
            continue

        file_size = source_file.stat().st_size
        if file_size > max_file_size_bytes:
            print(f"Skipping oversized file ({file_size / 1024**2:.2f} MiB): {source_file}")
            oversized_count += 1
            continue

        destination_file = output_root / source_file.relative_to(annotation_root)
        destination_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, destination_file)
        copied_count += 1

    return copied_count, oversized_count


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    copied_count, oversized_count = backup_annotations(
        args.annotation_root,
        args.output_root,
        args.exclude_files,
        int(args.max_file_size_mb * 1024**2),
    )
    print(f"Copied {copied_count} file(s); skipped {oversized_count} oversized file(s).")


if __name__ == "__main__":
    main()
