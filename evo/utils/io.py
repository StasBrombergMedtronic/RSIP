import os
import json
import re
import shutil
import gzip
from typing import Dict, Tuple, Type, List
import inspect
import numpy as np
import git
import re
from datetime import datetime


# //////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
IMG_EXTS = ('.bmp', '.png', '.tif', '.tiff', '.gif', '.jpg', '.jpeg')
VID_EXTS = ('.avi', '.mp4', '.ts')


# //////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
def case_names_from_dir(input_dir: str, case_list: List[str] = None):
    all_cases = [f.name for f in os.scandir(input_dir) if f.is_dir()]
    return all_cases if case_list is None else [c for c in all_cases if c in case_list]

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


def sort_strings_with_numbers(strings_list):
    def atof(text):
        try:
            retval = float(text)
        except ValueError:
            retval = text
        return retval

    def natural_keys(text):
        """
        alist.sort(key=natural_keys) sorts in human order
        http://nedbatchelder.com/blog/200712/human_sorting.html
        (See Toothy's implementation in the comments)
        float regex comes from https://stackoverflow.com/a/12643073/190597
        """
        return [atof(c) for c in re.split(r'[+-]?([0-9]+(?:[.][0-9]*)?|[.][0-9]+)', text)]

    return sorted(strings_list, key=natural_keys)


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
