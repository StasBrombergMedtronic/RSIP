from typing import Mapping, Any, List, Tuple, Dict, Optional, Iterable
from typing_extensions import Self

from .path_structure import PathStucture


class DataManager:
    def __init__(self):
        self._src_path_struct = PathStucture()
        self._dst_path_struct = PathStucture()
        self._dst_was_set = False

    @property
    def dst_directories(self) -> List[str]:
        return self._dst_path_struct.directories[0]

    @property
    def src_directories(self) -> List[str]:
        return self._src_path_struct.directories[0]

    def add_src(self, directories, patterns, parameters=None) -> Self:
        self._src_path_struct.add(directories, patterns, parameters)

        return self

    def set_dst(self, directories, patterns, parameters=None) -> Self:
        if self._dst_was_set:
            raise RuntimeError('You may set only one destination for a DataManager')

        self._dst_path_struct.add(directories, patterns, parameters)
        self._dst_was_set = True

        return self

    def discover_src_paths(self) -> List[Tuple[Dict[str, Any], List[str]]]:
        return self._src_path_struct.discover()

    def discover_dst_paths(self) -> List[Tuple[Dict[str, Any], List[str]]]:
        return self._dst_path_struct.discover()

    def form_src_paths(self, attributes: Mapping[str, Any], skip: Optional[Iterable[str]] = None) -> List[str]:
        return self._src_path_struct.form_paths(attributes, skip)

    def form_dst_paths(self, attributes: Mapping[str, Any], skip: Optional[Iterable[str]] = None) -> List[str]:
        return self._dst_path_struct.form_paths(attributes, skip)
