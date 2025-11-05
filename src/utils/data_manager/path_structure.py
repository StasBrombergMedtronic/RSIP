from typing import Optional, Union, Mapping, Any, Sequence, TypeVar, List, Tuple, Dict, Iterable
from typing_extensions import Self
from pathlib import Path
from dataclasses import dataclass
import os
import json
from hashlib import sha1

from useful_types import StrPath

from .paths import locate_files


@dataclass
class PathPatternInfo:
    directory: StrPath
    pattern: str
    parameters: Optional[Mapping[str, Any]]

    def __post_init__(self) -> None:
        if self.parameters:
            parameters_json = json.dumps(self.parameters).encode("utf-8")
            parameters_hash = sha1(parameters_json).hexdigest()
            self.directory = os.path.join(self.directory, parameters_hash)

    def to_path(self, **attributes: Any) -> str:
        if attributes:
            suffix = self.pattern.format(**attributes)
        else:
            suffix = self.pattern

        return os.path.join(self.directory, suffix)

    def to_path_pattern(self) -> str:
        return self.to_path()


class PathStucture:
    def __init__(self):
        self._sources: List[List[PathPatternInfo]] = []
        self._cardinality = None

    @property
    def directories(self) -> List[List[str]]:
        result = []

        for source in self._sources:
            result.append([info.directory for info in source])

        return result

    def add(self, directories: Union[Sequence[StrPath], StrPath], patterns: Union[Sequence[str], str], parameters: Optional[Union[Dict[str, Any], Sequence[Dict[str, Any]]]] = None) -> Self:
        if isinstance(directories, (str, Path)):
            directories = [directories]

        if isinstance(patterns, str):
            patterns = [patterns]

        if parameters is None:
            parameters = [{} for _ in range(len(patterns))]

        if isinstance(parameters, dict):
            parameters = [parameters]

        directories, patterns, parameters = broadcast_lists([directories, patterns, parameters])

        if self._cardinality is None:
            self._cardinality = len(directories)
        elif self._cardinality != len(directories):
            raise ValueError(f'Can not add a pattern of {len(directories)} paths what a previous pattern has {self._cardinality} paths.')

        source = [PathPatternInfo(directory=directory, pattern=pattern, parameters=params) for directory, pattern, params in zip(directories, patterns, parameters)]
        self._sources.append(source)

        return self

    def discover(self) -> List[Tuple[Dict[str, Any], List[str]]]:
        results = []

        for source in self._sources:
            path_patterns = [pattern.to_path_pattern() for pattern in source]
            results.extend(locate_files(*path_patterns))

        return results

    def form_paths(self, attributes: Mapping[str, Any], skip: Optional[Iterable[str]] = None) -> List[str]:
        if len(self._sources) > 1:
            raise ValueError('Forming paths is not supported when more than one source has been added.')

        source = self._sources[0]

        if skip is not None:
            attributes = {**attributes, **{name: f'{{{name}}}' for name in skip}}

        return [directory_pattern.to_path(**attributes) for directory_pattern in source]


T = TypeVar('T')


def broadcast_lists(lists: Sequence[List[T]]) -> List[List[T]]:
    lengths = set(map(len, lists))

    if 0 in lengths:
        raise ValueError('Got list of length zero.')

    if len(lengths - {1}) > 1:
        raise ValueError(f'Can not broadcast lists with lengths {list(map(len, lists))}.')

    length = max(lengths)
    lists = [list_ * length if len(list_) == 1 else list_ for list_ in lists]

    return lists
