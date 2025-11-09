from typing import Dict, Mapping, Hashable, Union, Sequence, Optional, Protocol, Set, Any, List

from useful_types import StrPath
import numpy as np

from rsip.src.typings import FileCache


class Experiment(Protocol):
    @classmethod
    def new(cls, name: str) -> 'Experiment':
        ...

    @classmethod
    def load(cls, name: str) -> 'Experiment':
        ...

    def flush(self) -> None:
        ...

    def set_scalar(self, name: str, variant: str, epoch: int, value: float) -> None:
        ...

    def set_image(self, image_name: str, sample_name: str, variant: str, epoch: int, image: Union[np.ndarray, StrPath], delete_when_done: bool = False) -> None:
        ...

    def set_file(self, name: str, filename: StrPath, **metadata: Any) -> None:
        ...

    def set_config(self, config: Mapping[str, Hashable]) -> None:
        ...

    def set_confusion_matrix(self, conf_mat: np.ndarray, labels: Sequence[str], variant: str, epoch: int) -> None:
        ...

    def set_model(self, path: StrPath, epoch: Optional[int] = None, name: str = 'model') -> None:
        ...

    def get_config(self) -> Dict[str, Hashable]:
        ...

    def get_model(self) -> str:
        ...

    def set_training_cases(self, cases: Set[Any]) -> None:
        ...

    def set_validation_cases(self, cases: Set[Any]) -> None:
        ...

    def set_test_cases(self, cases: Set[Any]) -> None:
        ...

    def add_tag(self, tag: str) -> None:
        ...

    def get_tags(self) -> List[str]:
        ...

    def get_file_cache(self, name: str, suffix: str = '') -> FileCache:
        ...
