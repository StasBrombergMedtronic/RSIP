from typing import Mapping, Any, Set, Optional, Tuple
import multiprocessing
from functools import partial

from useful_types import StrPath
from rich import print
from lightning import LightningDataModule
from torch.utils.data import DataLoader

from rsip.src.utils.probabilistic import group_random_partition
from rsip.src.utils.pytorch import MapDataset
from rsip.src.utils.data_manager import DataManager
from rsip.src.utils.io import read_lines, read_scans
from rsip.src.constants import TEST_SET_FILENAME

from .patterns import CASE_ID, AUG, SERIES
from .keys import IMG, TRUE_SEG_INDICES, AFFINE, INPUT_SEG_INDICES


class SegmentationDataModule(LightningDataModule):
    def __init__(self, src_directory: StrPath, src_parameters: Mapping[str, Any], src_patterns: Tuple[str, ...],
                 *, train_ratio: Optional[float] = None, use_offline_augs: bool = False, max_num_train_cases: Optional[int] = None,
                 training_cases: Optional[Set[str]] = None, validation_cases: Optional[Set[str]] = None, test_cases: Optional[Set[str]] = None):
        super().__init__()

        for name, cases in {'training_cases': training_cases, 'validation_cases': validation_cases, 'test_cases': test_cases}.items():
            if cases:
                raise ValueError(f'Expected {name} to be empty, got {cases}.')

        self._manager = DataManager().add_src(src_directory, src_patterns, src_parameters)
        self._train_ratio = train_ratio
        self._use_offline_augs = use_offline_augs
        self._max_num_train_cases = max_num_train_cases if max_num_train_cases is not None else float('inf')
        self._training_cases = (set() if training_cases is None else training_cases)
        self._validation_cases = (set() if validation_cases is None else validation_cases)
        self._test_cases = (set() if test_cases is None else test_cases)

    def setup(self, stage: str):
        assert stage in {'fit', 'predict'}, f'{stage = }'

        records = self._manager.discover_src_paths()

        if stage == 'fit':
            if self._train_ratio is None:
                raise TypeError('Trying to split to train/val but train_ratio was not set.')

            # Read test set case IDs and discard them from further use
            #TODO - move this to train script
            for case_id in read_lines(TEST_SET_FILENAME):
                self._test_cases.add(case_id)

            records = [record for record in records if record[0][CASE_ID] not in self._test_cases]

            # Split to train/val
            case_ids = [attributes[CASE_ID] for attributes, _ in records]
            training_list = group_random_partition(case_ids, self._train_ratio, seed=42)  # TODO check why `seed` does not seem to have an effect
            self._training_samples, self._validation_samples = [], []

            for (attributes, (img_filename, true_seg_filename, *input_seg_filename)), training in zip(records, training_list):
                offline_aug = (attributes[AUG] != 'no-aug')
                sample = {IMG: img_filename, TRUE_SEG_INDICES: true_seg_filename}

                if input_seg_filename:
                    sample[INPUT_SEG_INDICES] = input_seg_filename[0]

                # Phantom should never be in the validation set
                if attributes[SERIES] == 'phantom':
                    training = True

                if training:
                    if offline_aug and not self._use_offline_augs:
                        continue

                    if (attributes[CASE_ID] not in self._training_cases) and (len(self._training_cases) == self._max_num_train_cases):
                        continue

                    self._training_samples.append(sample)
                    self._training_cases.add(attributes[CASE_ID])
                else:
                    if offline_aug:
                        continue

                    self._validation_samples.append(sample)
                    self._validation_cases.add(attributes[CASE_ID])

            print(f'Using {len(self._training_samples)} Training Samples, {len(self._validation_samples)} Validation Samples ({len(self._training_samples) + len(self._validation_samples)} In Total).')
        else:
            self._samples = [{IMG: img_filename} for (_, img_filename) in records]
            print(f'Using {len(self._samples)} Samples.')

    def train_dataloader(self):
        return self._create_dataloader(self._training_samples, shuffle=True, drop_last=True)

    def val_dataloader(self):
        return self._create_dataloader(self._validation_samples, shuffle=False, drop_last=False)

    def _create_dataloader(self, data, **kwargs) -> DataLoader:
        dataset = MapDataset(data, transform=partial(read_scans, affine_key=AFFINE))
        num_workers = (multiprocessing.cpu_count() - 1)
        return DataLoader(dataset, batch_size=1, num_workers=num_workers, **kwargs)
