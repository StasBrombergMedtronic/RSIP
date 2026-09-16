from typing import Annotated, Tuple, Hashable, Dict, Optional, overload, Literal
import shutil
from pathlib import Path

from useful_types import StrPath
import typer
from typer import Option

from rsip.src.utils.io import write_json
from rsip.src.utils.experiment_manager import ClearMLExperiment


@overload
def download_model(experiment_name) -> Tuple[Path, Dict[str, Hashable]]:
    ...


@overload
def download_model(experiment_name, output_directory: Literal[None]) -> Tuple[Path, Dict[str, Hashable]]:
    ...


@overload
def download_model(experiment_name, output_directory: StrPath) -> Tuple[Path, Path]:
    ...


def download_model(experiment_name: str, output_directory: Optional[StrPath] = None):
    """Download last model checkpoint and configuration of a particular experiment.

    Args:
        experiment_name: The name of the experiment in the ClearML experiment tracking system.
        output_directory: Optional destination path. If not provided, the model checkpoint will be stored in ClearML's cache directory.

    Returns:
        Returns (checkpoint_path, configuration). If `output_directory` is provided, both `checkpoint_path` and `configuration` are file paths
            under `output_directory`, and `configuration` points to a .json file. If `output_directory` is not provided, `checkpoint_path`
            is under an arbitrary directory and `configuration` is a dictionary.
    """
    # Download weights and config
    experiment = ClearMLExperiment.load(experiment_name)
    src_model_path = experiment.get_model()
    config = experiment.get_config()

    # If no output directory was provided, return the model path provided by the experiment and the config as a dict
    if not output_directory:
        return Path(src_model_path), config

    # Copy to output directory
    output_directory: Path = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    # Keep downloaded artifacts identifiable by their ClearML experiment name.
    dst_model_path = output_directory.joinpath(f'{experiment_name}.ckpt')
    dst_config_path = output_directory.joinpath(f'{experiment_name}.json')
    shutil.copy(src_model_path, dst_model_path)
    write_json(dst_config_path, config, sort_keys=True)

    return dst_model_path, dst_config_path


def main(experiment_name: Annotated[str, Option(prompt=True)], output_directory: Annotated[str, Option(prompt=True)] = '') -> None:
    output_directory = output_directory if output_directory else None
    download_model(experiment_name, output_directory)


if __name__ == '__main__':
    typer.run(main)
