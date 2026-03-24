from typing import TypeAlias, Dict, Protocol, Union, Tuple, Optional

import torch


TensorDict: TypeAlias = Dict[str, torch.Tensor]


class FileCache(Protocol): #pragma: no cover
    def __getitem__(self, key: Union[str, Tuple[str]]) -> Optional[str]:
        ...

    def __setitem__(self, key: Union[str, Tuple[str]], value: str) -> None:
        ...
