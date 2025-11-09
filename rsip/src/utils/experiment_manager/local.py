from typing import Dict, Mapping, Union, Sequence, Optional, Hashable, DefaultDict, Set, Any, List, Tuple
from pathlib import Path
import os
import json
import shutil
from collections import defaultdict
from urllib.parse import quote

from useful_types import StrPath
from dotenv import load_dotenv
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from rsip.src.utils.io import write_lines, write_json, read_lines


plt.switch_backend('agg')
load_dotenv(override=True)
_ROOT_DIRECTORY_ENVVAR_NAME = 'EXPERIMENTS_DIRECTORY'


class FileCache:
    def __init__(self, directory: StrPath, suffix: str = ''):
        self._directory = Path(directory)
        self._directory.mkdir(parents=True, exist_ok=True)
        self._suffix = suffix

    def __getitem__(self, key: Union[str, Tuple[str]]) -> Optional[str]:
        filename = self._make_filename(key)

        if filename.is_file():
            return str(filename)
        else:
            return None

    def __setitem__(self, key: Union[str, Tuple[str]], value: str) -> None:
        dst_filename = self._make_filename(key)
        dst_filename.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy(value, dst_filename)

    def _make_filename(self, key) -> Path:
        key = (key,) if isinstance(key, str) else key
        key = [quote(part, safe='') for part in key]
        filename = self._directory.joinpath(*key).with_suffix(self._suffix)

        return filename


class LocalExperiment:
    def __init__(self, *, _name: str, _must_exist: bool = False, _must_not_exist: bool = False):
        root_directory = os.getenv(_ROOT_DIRECTORY_ENVVAR_NAME, None)

        if root_directory is None:
            raise ValueError(f'Trying to use the local experiment manager, but the {_ROOT_DIRECTORY_ENVVAR_NAME} environment variable is not set.')

        root_directory = Path(root_directory)

        if not root_directory.is_absolute():
            raise ValueError(f'The {_ROOT_DIRECTORY_ENVVAR_NAME} environment variable must be an absolute path.')

        directory = root_directory.joinpath(_name)

        if _must_exist and not directory.is_dir():
            raise ValueError(f'Experiment directory {directory} does not exist.')

        if _must_not_exist and directory.is_dir():
            raise ValueError(f'Experiment directory {directory} already exists.')

        directory.mkdir(exist_ok=True, parents=True)
        self._directory = directory

        self._scalars: DefaultDict[str, DefaultDict[str, Dict[int, float]]] = defaultdict(lambda: defaultdict(dict))

    @classmethod
    def new(cls, name: str) -> 'LocalExperiment':
        return cls(_name=name, _must_not_exist=True)

    @classmethod
    def load(cls, name: str) -> 'LocalExperiment':
        return cls(_name=name, _must_exist=True)

    def flush(self) -> None:
        pass

    def set_scalar(self, name: str, variant: str, epoch: int, value: float) -> None:
        scalars = self._scalars[name]
        scalars[variant][epoch] = value
        fig, ax = plt.subplots(figsize=(10, 7))

        for variant, scalars in self._scalars[name].items():
            epochs = list(scalars.keys())
            values = list(scalars.values())
            ax.plot(epochs, values, label=variant)

        ax.set_xlabel('epochs')
        ax.set_ylabel(name)
        ax.set_title(self._directory.name)
        ax.legend()
        dst_path = self._directory.joinpath('scalars', name).with_suffix('.webp')
        dst_path.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(dst_path)
        plt.close(fig)

    def set_image(self, image_name: str, sample_name: str, variant: str, epoch: int, image: Union[np.ndarray, StrPath], delete_when_done: bool = False) -> None:
        suffix = '.webp' if isinstance(image, np.ndarray) else Path(image).suffix
        dst_path = self._directory.joinpath(image_name, f'epoch={epoch}', variant, sample_name).with_suffix(suffix)
        dst_path.parent.mkdir(exist_ok=True, parents=True)

        if isinstance(image, np.ndarray):
            fig, ax = plt.subplots()
            ax.imshow(image)
            fig.savefig(dst_path)
            plt.close(fig)
        else:
            shutil.copy(image, dst_path)

            if delete_when_done and not Path(image).samefile(dst_path):
                os.remove(image)

    def set_file(self, name: str, filename: StrPath, **metadata: Any) -> None:
        shutil.copy(filename, self._files_directory.joinpath('files', name, Path(filename.name)))

        if metadata:
            write_json(self._files_directory.joinpath('files', name, 'metadata.json'), metadata)

    def set_config(self, config: Mapping[str, Hashable]) -> None:
        config_json = json.dumps(config, indent=4)
        self._config_filename.write_text(config_json)

    def set_confusion_matrix(self, conf_mat: np.ndarray, labels: Sequence[str], variant: str, epoch: int) -> None:
        labels = list(labels)
        fig, ax = plt.subplots(figsize=(10, 7))
        sns.heatmap(conf_mat, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel('Predicted Labels')
        ax.set_ylabel('True Labels')
        ax.set_title('Confusion Matrix')
        dst_path = self._directory.joinpath('confusion-matrix', f'epoch={epoch}', variant).with_suffix('.webp')
        dst_path.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(dst_path)
        plt.close(fig)

    def set_model(self, path: StrPath, epoch: Optional[int] = None, name: str = 'model') -> None:
        self._models_directory.mkdir(exist_ok=True, parents=True)
        dst_path = self._models_directory.joinpath(name)
        shutil.copy(path, dst_path)

        with self._models_directory.joinpath(f'{name}-epochs.txt').open('a') as f:
            f.write(f'{epoch}\n')

    def get_config(self) -> Dict[str, Hashable]:
        config_json = self._config_filename.read_text()
        config = json.loads(config_json)

        return config

    def get_model(self) -> str:
        paths = [path for path in self._models_directory.glob('*') if not path.name.endswith('_epochs.txt')]

        if not paths:
            raise ValueError(f'No models found for experiment {self._directory}')

        if len(paths) > 1:
            raise ValueError(f'{len(paths)} models found for experiment {self._directory}, only one model per experiment is supported.')

    def set_training_cases(self, cases: Set[Any]) -> None:
        write_lines(self._training_set_filename, cases, sort=True)

    def set_validation_cases(self, cases: Set[Any]) -> None:
        write_lines(self._validation_set_filename, cases, sort=True)

    def set_test_cases(self, cases: Set[Any]) -> None:
        write_lines(self._test_set_filename, cases, sort=True)

    def add_tag(self, tag: str) -> None:
        tags = self.get_tags()
        tags.append(tag)
        write_lines(self._tags_filename, tags)

    def get_tags(self) -> List[str]:
        if self._tags_filename.is_file():
            return read_lines(self._tags_filename)
        else:
            return []

    def get_file_cache(self, name: str, suffix: str = '') -> FileCache:
        return FileCache(self._storage_directory.joinpath(name), suffix)

    @property
    def _config_filename(self) -> Path:
        return self._directory.joinpath('config.json')

    @property
    def _models_directory(self) -> Path:
        return self._directory.joinpath('models')

    @property
    def _files_directory(self) -> Path:
        return self._directory.joinpath('files')

    @property
    def _training_set_filename(self) -> Path:
        return self._directory.joinpath('training_set.txt')

    @property
    def _validation_set_filename(self) -> Path:
        return self._directory.joinpath('validation_set.txt')

    @property
    def _test_set_filename(self) -> Path:
        return self._directory.joinpath('test_set.txt')

    @property
    def _tags_filename(self) -> Path:
        return self._directory.joinpath('tags.txt')

    @property
    def _storage_directory(self) -> Path:
        return self._directory.joinpath('storage')
