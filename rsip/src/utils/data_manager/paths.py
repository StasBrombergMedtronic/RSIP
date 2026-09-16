from typing import List, Set, Tuple, Any, Mapping, Callable, Optional, Dict
import glob
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import os
import platform
from urllib.parse import quote_plus

from useful_types import StrPath
from filelock import FileLock
import fsspec


def locate_files(*patterns: str) -> List[Tuple[Dict[str, str], List[str]]]:
    primary_pattern, *secondary_patterns = patterns
    primary_pattern, fs = _make_filesystem(primary_pattern)
    secondary_patterns_and_fss = [_make_filesystem(secondary_pattern) for secondary_pattern in secondary_patterns]

    # Locate all files matching the primary pattern
    glob_pattern = _user_pattern_to_glob_pattern(primary_pattern)
    re_pattern = _user_pattern_to_re_pattern(primary_pattern)
    primary_paths = _glob_files(fs, glob_pattern)
    results = []

    for primary_path in primary_paths:
        # ``glob`` returns native backslash-separated paths on Windows, while
        # user patterns are normalized to POSIX form before the regular
        # expression is built. Normalize both sides before matching so an
        # existing Windows file is not incorrectly discarded.
        match = re.fullmatch(re_pattern, _as_posix(primary_path))

        if not match:
            continue

        params = match.groupdict()
        result = (params, [primary_path])

        for secondary_pattern, secondary_fs in secondary_patterns_and_fss:
            secondary_path = secondary_pattern.format(**params)

            if not secondary_fs.exists(secondary_path):
                break

            result[1].append(secondary_path)
        else:
            results.append(result)

    return results


def _glob_files(fs: fsspec.AbstractFileSystem, pattern: str) -> List[str]:
    if getattr(fs, "protocol", None) in ("file", "local", ("file", "local")):
        return glob.glob(pattern)

    return fs.glob(pattern)


def parmetrized_directory(directory: StrPath, parameters: Mapping[str, Any]) -> str:
    if not parameters:
        return directory

    parameters = dict(sorted(parameters.items(), key=lambda item: item[0]))
    parameters = [f'{key}={value}' for key, value in parameters.items()]
    parameters = ';'.join(parameters)
    return os.path.join(directory, quote_plus(parameters))


class directory_lock:
    def __init__(self, directory: str, remove_on_acquire: bool = False, logger: Optional[Callable[[str], None]] = None):
        assert not directory.endswith('.lock')
        self._directory = Path(directory)
        filename = self._directory.with_name(self._directory.name + '.lock')

        self._remove_on_acquire = remove_on_acquire
        self._filelock = FileLock(filename)

        if logger is None:
            self._logger = lambda s: None
        else:
            self._logger = logger

    def __enter__(self):
        self._logger(f'Acquiring lock for directory {self._directory}')
        result = self._filelock.__enter__()

        if self._remove_on_acquire and self._directory.is_dir():
            self._logger(f'Removing directory {self._directory}')

            if platform.system() == 'Linux':
                os.system(f'rm -rf "{self._directory}"')
            else:
                shutil.rmtree(self._directory)

        return result

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._filelock.__exit__(exc_type, exc_val, exc_tb)


def _make_filesystem(pattern: str) -> Tuple[str, fsspec.AbstractFileSystem]:
    protocol_pattern = pattern.split('://')

    if len(protocol_pattern) == 1:
        protocol = 'file'
        pattern = protocol_pattern[0]
    elif len(protocol_pattern) == 2:
        protocol, pattern = protocol_pattern
    else:
        raise ValueError(f'Got unexpected {pattern = }')

    if protocol == 'file':
        fs = fsspec.filesystem('local')
    else:
        raise NotImplementedError(f'The {protocol} filesystem is not supported.')

    return pattern, fs


def  _user_pattern_to_re_pattern(pattern: str) -> str:
    """In Python regex, named capturing groups are expressed using (?P<name>.+) and backreferences are expressed using (?P=name).
    Named capturing groups and backreferences in user patterns are expressed using `{name}` for ease of use.
    """
    pattern = _as_posix(pattern)

    names: Set[str] = set()
    parts: List[str] = []
    current_start = 0

    for m in re.finditer('\{[^\{\}]+\}', pattern):
        start = m.start()
        end = m.end()
        name = pattern[start + 1: end - 1]  # excluding the curly braces
        parts.append(re.escape(pattern[current_start: start]))
        replacement = f'(?P<{name}>.+)' if name not in names else f'(?P={name})'
        parts.append(replacement)
        names.add(name)
        current_start = end

    parts.append(pattern[current_start: ])
    return ''.join(parts)


def _user_pattern_to_glob_pattern(pattern: str) -> str:
    return re.sub('\{[^\{\}]+\}', '*', pattern)


def _as_posix(path: str) -> str:
    path = str(PurePosixPath(PureWindowsPath(path)))

    if path.startswith('\\'):
        path = path[1:]
    elif path[0].isalpha() and path[1]==':': #windows path
        path = path[:2] + path[3:] #skip 2nd "\"

    return path
