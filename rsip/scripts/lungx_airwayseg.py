from rsip.src.utils.volumes.intensity import standardize_HU_values
import shutil
from pathlib import Path
import nibabel as nib
import torch
import os



def process_scan(scan_dir: Path, segs_root: Path, dry_run: bool = False):
    """
    scan_dir structure: scans_root/SCAN_NAME
    seg path: segs_root/SCAN_NAME/AirwaysSegmentation.nii.gz
    """
    scan_name = scan_dir.name
    seg_file = segs_root / scan_name / "AirwaysSegmentation.nii.gz"

    if not seg_file.exists():
        print(f"[WARN] Segmentation missing for scan: {scan_name} -> {seg_file}")
        return

    # Iterate over SEQUENCE folders
    for seq_dir in scan_dir.iterdir():
        if not seq_dir.is_dir():
            continue

        # Find nii.gz files in sequence folder
        nii_files = sorted(seq_dir.glob("*.nii.gz"))

        if not nii_files:
            print(f"[WARN] No nii.gz found in: {seq_dir}")
            continue

        # Pick the first (or you can enforce exactly one)
        ct_file = nii_files[0]
        target_ct_file = seq_dir / "CT.nii.gz"
        target_seg_file = seq_dir / "AirwaysSegmentation.nii.gz"

        # Rename scan to CT.nii.gz
        if ct_file.name != "CT.nii.gz":
            if target_ct_file.exists():
                print(f"[WARN] Target CT already exists, skipping rename: {target_ct_file}")
            else:
                print(f"[INFO] Rename: {ct_file} -> {target_ct_file}")
                if not dry_run:
                    ct_file.rename(target_ct_file)

        # Copy segmentation
        print(f"[INFO] Copy seg: {seg_file} -> {target_seg_file}")
        if not dry_run:
            shutil.copy2(seg_file, target_seg_file)


def main_organize():
    scans_root = Path('D:/lungx/manifest-cgqtDj7Y2699835271585651107/SPIE-AAPM Lung CT Challenge_nii')
    segs_root = Path('D:/lungx/manifest-cgqtDj7Y2699835271585651107/AirwaysSegmentation_resultsV2')

    if not scans_root.exists():
        raise FileNotFoundError(f"Scans root not found: {scans_root}")
    if not segs_root.exists():
        raise FileNotFoundError(f"Segmentations root not found: {segs_root}")

    for scan_dir in scans_root.iterdir():
        if scan_dir.is_dir():
            process_scan(scan_dir, segs_root)



def match_percentiles(nifti_path, output_path, ref_p5=-1023, ref_p95=135):
    img = nib.load(nifti_path)
    data = img.get_fdata()
    volume = torch.tensor(data)  # add batch and channel dims
    volume = standardize_HU_values(volume, ref_p5, ref_p95)
    data = volume.squeeze().cpu().detach().numpy()
    img = nib.Nifti1Image(data, img.affine, img.header)
    nib.save(img, nifti_path)
    print(f"Saved mapped NIfTI to {output_path}")


def find_ct_files(root_dir, filename="CT.nii.gz"):
    """
    Recursively find all CT.nii.gz under root_dir.
    """
    root_dir = Path(root_dir)
    return list(root_dir.rglob(filename))


def main_standartize_hu(root_dir, output_dir=None, overwrite=True):
    """
    Process all CT.nii.gz files found in root_dir.
    - If overwrite=True: saves directly into original file path
    - Else: saves into output_dir preserving folder structure
    """
    root_dir = Path(root_dir)
    files = find_ct_files(root_dir)

    if not files:
        print(f"[!] No CT.nii.gz files found under {root_dir}")
        return

    print(f"[+] Found {len(files)} files to process")

    for ct_path in files:
        try:
            if overwrite:
                out_path = ct_path
            else:
                if output_dir is None:
                    raise ValueError("output_dir must be provided if overwrite=False")

                output_dir = Path(output_dir)
                rel_path = ct_path.relative_to(root_dir)
                out_path = output_dir / rel_path
                out_path.parent.mkdir(parents=True, exist_ok=True)

            match_percentiles(ct_path, out_path)

        except Exception as e:
            print(f"[X] Failed processing {ct_path}: {e}")


def fix_airways_affine(root_dir: str, seg_name="AirwaysSegmentation.nii.gz", ct_name="CT.nii.gz",
                       overwrite=True, output_suffix="_fixedAffine"):
    """
    Recursively scan root_dir for folders containing both CT and segmentation NIfTI files.
    Overwrite segmentation affine with CT affine and save.

    Args:
        root_dir (str): root directory to search.
        seg_name (str): segmentation filename.
        ct_name (str): CT filename.
        overwrite (bool): if True, overwrite the segmentation file.
        output_suffix (str): suffix used if overwrite=False.
    """
    root_dir = Path(root_dir)
    if not root_dir.exists():
        raise FileNotFoundError(f"Root directory does not exist: {root_dir}")

    fixed_count = 0

    for dirpath, _, filenames in os.walk(root_dir):
        filenames = set(filenames)
        if ct_name in filenames and seg_name in filenames:
            folder = Path(dirpath)
            ct_path = folder / ct_name
            seg_path = folder / seg_name

            print(f"\nProcessing folder: {folder}")
            print(f"  CT:  {ct_path}")
            print(f"  SEG: {seg_path}")

            # Load images
            ct_img = nib.load(str(ct_path))
            seg_img = nib.load(str(seg_path))

            # Create new segmentation image with CT affine but same data & header
            seg_data = seg_img.get_fdata()

            # Make a copy of header to avoid modifying original
            new_header = seg_img.header.copy()

            # Important: update qform/sform codes too
            new_seg_img = nib.Nifti1Image(seg_data, affine=ct_img.affine, header=new_header)


            # Output path
            if overwrite:
                out_path = seg_path
            else:
                out_path = seg_path.with_name(seg_path.stem.replace(".nii", "") + output_suffix + ".nii.gz")

            nib.save(new_seg_img, str(out_path))
            print(f"  ✅ Saved: {out_path}")

            fixed_count += 1

    print(f"\nDone ✅ Fixed affine in {fixed_count} folder(s).")



if __name__ == "__main__":
    #main_standartize_hu('D:/lungx/manifest-cgqtDj7Y2699835271585651107/SPIE-AAPM Lung CT Challenge_nii')
    fix_airways_affine('D:/lungx/manifest-cgqtDj7Y2699835271585651107/SPIE-AAPM Lung CT Challenge_nii')