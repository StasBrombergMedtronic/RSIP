import os
import tarfile
import shutil
import tempfile
from pathlib import Path


def extract_all_tars(root_dir, output_dir=None, min_files=180):
    root_dir = Path(root_dir)
    output_dir = Path(output_dir) if output_dir else root_dir

    for path in root_dir.rglob("*.tar"):  # recursively find .tar files
        try:
            # Create final extraction target
            extract_path = output_dir / path.relative_to(root_dir).with_suffix("")

            # Temporary folder for safe extraction
            with tempfile.TemporaryDirectory() as tmpdir:
                tmpdir = Path(tmpdir)

                with tarfile.open(path, "r:*") as tar:
                    safe_extract(tar, tmpdir)

                # Count extracted files
                extracted_files = [p for p in tmpdir.rglob("*") if p.is_file()]
                file_count = len(extracted_files)

                if file_count > min_files:
                    extract_path.mkdir(parents=True, exist_ok=True)
                    # Copy files from temp to final folder
                    for src in extracted_files:
                        dst = extract_path / src.relative_to(tmpdir)
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src, dst)

                    print(f"Extracted {file_count} files: {path} → {extract_path}")
                else:
                    print(f"Skipped {path} (only {file_count} files)")

        except Exception as e:
            print(f"Failed to extract {path}: {e}")


def safe_extract(tar, path):
    """Prevent path traversal vulnerabilities."""
    for member in tar.getmembers():
        member_path = Path(path) / member.name
        if not str(member_path.resolve()).startswith(str(path.resolve())):
            print(f"Skipping suspicious path: {member.name}")
            continue
        tar.extract(member, path=path)


# Example usage:
extract_all_tars(
    "D:/gradient/mdt_lungs_seg/Medtronic9-30DEC2025/dicomweb/studies"
)