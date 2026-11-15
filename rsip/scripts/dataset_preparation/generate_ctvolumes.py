"""Generate ctvolume files for processed CT datasets.

This script iterates over case folders and generates ctvolume files from CT.nii.gz.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys

from rsip.src.utils.io import load_nifti_np, write_ctvolume
from rsip.scripts.dataset_preparation.common import (
    iter_case_folders,
    get_max_workers,
)


def _render_progress(prefix, current, total, width=30):
    """
    Render a simple progress bar to stdout.

    Uses carriage returns to update in-place and prints a newline on completion.
    """
    if total <= 0:
        return
    filled = int(width * current / total)
    bar = "#" * filled + "-" * (width - filled)
    sys.stdout.write(f"\r{prefix} [{bar}] {current}/{total}")
    sys.stdout.flush()
    if current >= total:
        sys.stdout.write("\n")
        sys.stdout.flush()


def generate_ctvolumes(
    dataset_roots: list[str | Path],
    max_workers: int | None = None,
    show_progress: bool = True,
    progress_prefix: str = "CTVolume generation",
    overwrite: bool = False,
) -> dict[str, object]:
    """Generate ctvolume files for all cases in dataset roots.
    
    Args:
        dataset_roots: List of directories containing processed case folders.
        max_workers: Number of parallel threads; None or 1 runs sequentially.
        show_progress: Whether to display progress bar.
        progress_prefix: Label prefix for progress bar.
        overwrite: Whether to overwrite existing ctvolume files (default: False).
        
    Returns:
        Report dictionary with statistics on processed cases.
        
    Raises:
        ValueError: If dataset_roots is empty.
        FileNotFoundError: If any dataset root doesn't exist.
    """
    if not dataset_roots:
        raise ValueError("dataset_roots cannot be empty.")
    dataset_root_paths = [Path(root) for root in dataset_roots]
    missing_roots = [root for root in dataset_root_paths if not root.exists()]
    if missing_roots:
        missing_text = ", ".join(str(root) for root in missing_roots)
        raise FileNotFoundError(f"Dataset root not found: {missing_text}")
    
    case_folders = iter_case_folders(dataset_root_paths)
    
    report = {
        "cases_total": len(case_folders),
        "cases_processed": 0,
        "cases_skipped": [],
        "cases_failed": [],
    }
    
    def _process_case(case_folder: Path):
        """Process a single case folder to generate ctvolume."""
        case_id = case_folder.name
        ctvolume_path = case_folder / "ctvolume"
        
        # Skip if ctvolume already exists and overwrite is False
        if ctvolume_path.exists() and not overwrite:
            return ("skipped", case_id)
        
        scan_path = case_folder / 'CT.nii.gz'
        
        # Skip if CT.nii.gz doesn't exist
        if not scan_path.exists():
            return ("skipped", case_id)
        
        try:
            scan, affine, header = load_nifti_np(scan_path, IAL_orientation=True)
            # save as ctvolume for debug
            write_ctvolume(ctvolume_path, scan, affine, to_big_endian_u2=True)
            return ("processed", case_id)
        except Exception as e:
            print(f"\nFailed to generate ctvolume for {case_id}: {e}")
            return ("failed", case_id)
    
    total_cases = len(case_folders)
    if show_progress:
        _render_progress(progress_prefix, 0, total_cases)
    
    workers = get_max_workers(max_workers, total_cases)
    
    if workers <= 1:
        # Sequential processing
        completed = 0
        for case_folder in case_folders:
            status, case_id = _process_case(case_folder)
            if status == "processed":
                report["cases_processed"] += 1
            elif status == "skipped":
                report["cases_skipped"].append(case_id)
            elif status == "failed":
                report["cases_failed"].append(case_id)
            completed += 1
            if show_progress:
                _render_progress(progress_prefix, completed, total_cases)
    else:
        # Parallel processing
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_folder = {
                executor.submit(_process_case, folder): folder for folder in case_folders
            }
            completed = 0
            for future in as_completed(future_to_folder):
                try:
                    status, case_id = future.result()
                    if status == "processed":
                        report["cases_processed"] += 1
                    elif status == "skipped":
                        report["cases_skipped"].append(case_id)
                    elif status == "failed":
                        report["cases_failed"].append(case_id)
                except Exception as exc:
                    folder = future_to_folder[future]
                    case_id = folder.name
                    print(f"\nException processing {case_id}: {exc}")
                    report["cases_failed"].append(case_id)
                completed += 1
                if show_progress:
                    _render_progress(progress_prefix, completed, total_cases)
    
    print(
        f"CTVolume generation summary: "
        f"total={report['cases_total']}, "
        f"processed={report['cases_processed']}, "
        f"skipped={len(report['cases_skipped'])}, "
        f"failed={len(report['cases_failed'])}"
    )
    
    return report


if __name__ == "__main__":
    # Example usage - adjust paths as needed
    dataset_roots = [
        Path(r"/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii"),
        Path(r"/NAS/Medical/Lungs/Medtronic/lung_seg/medtronic_500_final_test")
    ]
    
    report = generate_ctvolumes(dataset_roots,
                                max_workers=12,
                                show_progress=True)