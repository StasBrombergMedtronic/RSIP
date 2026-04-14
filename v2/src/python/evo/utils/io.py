import os
import re
import sys
import git
import gzip
import json
import nrrd
import shutil
import inspect
import numpy as np
import pandas as pd
import nibabel as nib
from pathlib import Path
from datetime import datetime, date
from typing import Dict, Tuple, Type, List

from evo.common.pose_3d import Pose3D

# //////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
IMG_EXTS = ('.bmp', '.png', '.tif', '.tiff', '.gif', '.jpg', '.jpeg')
VID_EXTS = ('.avi', '.mp4', '.ts')


# //////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
def case_names_from_dir(input_dir: str, case_list: List[str] = None) -> List[str]:
    all_cases = [f.name for f in os.scandir(input_dir) if f.is_dir()] if case_list is None else case_list
    assert all(case_id in os.listdir(input_dir) for case_id in all_cases), f"Not all cases exist in input dir!"
    return all_cases

def load_optional_np_file(filepath: str):
    if os.path.isfile(filepath):
        return np.load(filepath, allow_pickle=True)
    else:
        return None

def read_json(file_path: str):
    with open(file_path, "r") as fp:
        d = json.load(fp)
    return d


def write_json(args: Dict, file_path: str):
    with open(file_path, "w") as file:
        json.dump(args, file, indent='\t')


def get_image_names(dir_path: str, exts=IMG_EXTS):
    exts = set(exts)
    fns = os.listdir(dir_path)
    fns = [fn for fn in fns if os.path.splitext(fn.lower())[1] in exts]
    return fns


def get_video_names(dir_path: str, exts=VID_EXTS):
    return get_image_names(dir_path, exts)


def sort_strings_with_numbers(strings_list: List[str]) -> List[str]:
    return sorted(strings_list, key=lambda s: [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', s)])


def extract_date_and_version(file_name: str) -> tuple:
    date_match = re.search(r'\d{4}_\d{2}_\d{2}', file_name)
    date_str = date_match.group(0) if date_match else None
    date = datetime.strptime(date_str, r'%Y_%m_%d') if date_str else datetime.min
    version_match = re.search(r'_v(\d+)', file_name)
    version = int(version_match.group(1)) if version_match else 0
    return (date, version)
    

def sort_strings_with_date_and_ver(str_lst: List[str]) -> List[str]:
    return sorted(str_lst, key=extract_date_and_version)


def unzip(file_in: str, file_out: str):
    with gzip.open(file_in, 'rb') as f_in:
         with open(file_out, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)


def get_class_default_cfg(class_type: Type) -> Dict:
    signature = inspect.signature(class_type.__init__)
    params = signature.parameters

    return {name: param.default for name, param in params.items() if param.default is not param.empty}


def prepare_cfg(class_type: Type, args: Dict) -> Dict:
    cfg = get_class_default_cfg(class_type)
    for arg in cfg:
        if arg in args:
            cfg[arg] = args[arg]
    return cfg


def init_obj_from_args(class_type: Type, args: Dict) -> Tuple[Type, Dict]: # TODO: is Type the correct type?
    cfg = prepare_cfg(class_type, args)
    obj = class_type(**cfg)
    return obj, cfg


def get_git_hash() -> str:
    cur_dir = os.getcwd()
    os.chdir(os.path.dirname(__file__))

    repo = git.Repo(search_parent_directories=True)
    sha = repo.head.object.hexsha

    os.chdir(cur_dir)
    return sha


def get_date_time_str() -> str:
    dt_now = datetime.now()
    return dt_now.strftime("%Y_%m_%d_%H_%M_%S")


def find_txt_files(files_dir: str) -> List[str]:
    txt_files = []
    for dirpath, _, filenames in os.walk(files_dir):
        for file in filenames:
            if file.endswith('.txt'):
                txt_files.append(os.path.join(dirpath, file))
    return txt_files


def create_dir(dir_path: str, exist_ok: bool, assert_is_empty: bool):
    if os.path.exists(dir_path) and assert_is_empty:
        assert not any(os.scandir(dir_path)), "output directory is not empty!"
    os.makedirs(dir_path, exist_ok=exist_ok)


def copy_file(src_path: str, dest_dir: str) -> None:
    """Copy a file to a destination directory if not already there."""
    filename = os.path.basename(src_path)
    dest_path = os.path.join(dest_dir, filename)
    if os.path.abspath(src_path) != os.path.abspath(dest_path):
        shutil.copy(src_path, dest_dir)


def get_separator(file_path: str) -> str:
    sep = None
    if any(file_path.endswith(ext) for ext in {'.txt', '.tsv'}):
        sep = '\t'
    elif file_path.endswith('.csv'):
        sep = ','
    else:
        raise ValueError("File must be .csv, .tsv, or .txt")
    
    return sep


def nan_to_none(val):
    if isinstance(val, dict):
        return {k: nan_to_none(v) for k, v in val.items()}
    return None if (val is not None and isinstance(val, float) and np.isnan(val)) else val


def read_table_from_txt_tsv_csv(file_path: str, headers: List[str]) -> Dict:
    df = pd.read_csv(file_path, sep=get_separator(file_path))
    assert set(headers).issubset(df.columns), f"Input file must contain columns: {headers}"
    table_dict = {row[headers[0]]: {h: row[h] for h in headers[1:]} for _, row in df.iterrows()}
    for k, v in table_dict.items():
        table_dict[k] = nan_to_none(v)
    return table_dict


def write_table_to_txt_tsv_csv(data: List[Dict], file_path: str, header_names: List[str] = None):
    df = pd.DataFrame(data)
    df = df[data[0].keys()]
    df.columns = header_names if header_names is not None else df.columns
    df.to_csv(file_path, sep=get_separator(file_path), index=False)


def get_dirname(path: str) -> str:
    return os.path.dirname(path)


def convert_to_serializable(obj: object) -> object:
    """Convert objects to JSON-serializable format."""
    if isinstance(obj, Pose3D):
        obj = obj.as_matrix().tolist()
    elif isinstance(obj, np.ndarray):
        obj = obj.tolist()
    elif isinstance(obj, (list, tuple)):
        obj = [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, (np.integer, np.int32, np.int64)):
        obj = int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        obj = float(obj)
    elif isinstance(obj, Path):
        obj = str(obj)
    elif obj is None:
        obj = None
    return obj


def load_nifti_data(nifti_file_path: str) -> np.ndarray:
    regions_seg = nib.load(nifti_file_path).get_fdata().astype(np.uint8)
    return regions_seg


def load_nrrd_data(nrrd_file_path: str) -> tuple:
    data, header = nrrd.read(nrrd_file_path)
    return data, header


def load_vtk_volume(vtk_file_path: str) -> np.ndarray:
    with open(vtk_file_path, 'rb') as f:
        dims = None
        while True:
            line = f.readline()
            if line.startswith(b'DIMENSIONS'):
                parts = line.split()
                dims = (int(parts[3]), int(parts[2]), int(parts[1]))  # Z, Y, X
            if b'LOOKUP_TABLE' in line:
                break
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(dims)
    return data


def save_run_cfg(args_dict: Dict, output_path: str):
    date_str = date.today().strftime("%b-%d-%Y")
    run_config_file_name = f'run_cfg_{date_str}.json'
    write_json(args_dict, os.path.join(output_path, run_config_file_name))


def save_cli_args(args_dict: Dict, output_path: str, include_git_info: bool = False):
    script_path = os.path.abspath(sys.argv[0])
    cli_args = []
    for key, value in args_dict.items():
        if isinstance(value, list):
            cli_args.append(f"--{key} {' '.join(map(str, value))}")
        else:
            cli_args.append(f"--{key} {value}")

    cli_text = f"# Script: {script_path}\n"
    if include_git_info:
        try:
            repo = git.Repo(os.getcwd(), search_parent_directories=True)
            git_hash = repo.head.commit.hexsha
            is_dirty = repo.is_dirty(untracked_files=True)
            cli_text += f"# Git hash: {git_hash}\n"
            cli_text += f"# Uncommitted changes: {is_dirty}\n"
        except git.InvalidGitRepositoryError:
            cli_text += "# Git info: not a git repository\n"
    cli_text += f"python {script_path} \\\n  " + " \\\n  ".join(cli_args)
    cli_path = os.path.join(output_path, 'cli.txt')
    with open(cli_path, 'w') as f:
        f.write(cli_text)
    print(f"Saved CLI arguments to {cli_path}")


def save_cli_args_SYS(output_path: str, include_git_info: bool = False):
    """Save the actual CLI command used to run the script."""
    script_path = os.path.abspath(sys.argv[0])
    
    cli_text = f"# Script: {script_path}\n"
    if include_git_info:
        try:
            repo = git.Repo(os.getcwd(), search_parent_directories=True)
            git_hash = repo.head.commit.hexsha
            is_dirty = repo.is_dirty(untracked_files=True)
            cli_text += f"# Git hash: {git_hash}\n"
            cli_text += f"# Uncommitted changes: {is_dirty}\n"
        except git.InvalidGitRepositoryError:
            cli_text += "# Git info: not a git repository\n"
    
    # Use actual sys.argv to capture exactly what user typed
    cli_text += f"python {' '.join(sys.argv)}"
    cli_path = os.path.join(output_path, 'cli.txt')
    with open(cli_path, 'w') as f:
        f.write(cli_text)
    print(f"Saved CLI arguments to {cli_path}")
