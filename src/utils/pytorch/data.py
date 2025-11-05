import numpy as np
import torch
from torch.utils.data import Dataset


import pickle
from typing import Callable, Sequence, TypeVar


class MapDataset(Dataset):
    """You can use this dataset in a multi-worker DataLoader without the copy-on-read memory bloating.

    Based on: https://ppwwyyxx.com/blog/2022/Demystify-RAM-Usage-in-Multiprocess-DataLoader
    And: https://github.com/ppwwyyxx/RAM-multiprocess-dataloader/blob/main/serialize.py
    """
    T = TypeVar('T')
    R = TypeVar('R')

    def __init__(self, data: Sequence[T], transform: Callable[[T], R]):
        data = [np.frombuffer(pickle.dumps(datum), dtype=np.uint8) for datum in data]
        self._addr = torch.from_numpy(np.cumsum([len(datum) for datum in data]))
        self._data = torch.from_numpy(np.concatenate(data))
        self._transform = transform

    def __getitem__(self, index: int) -> R:
        start = 0 if index == 0 else self._addr[index - 1].item()
        end = self._addr[index].item()
        datum = pickle.loads(memoryview(self._data[start: end].numpy()))
        return self._transform(datum)

    def __len__(self) -> int:
        return len(self._addr)
