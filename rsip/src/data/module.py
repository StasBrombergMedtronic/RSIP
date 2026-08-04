from typing import Mapping, Any, Set, Optional, Tuple, Dict
import multiprocessing
from functools import partial
import json
from pathlib import Path

from useful_types import StrPath
from rich import print
from lightning import LightningDataModule
from torch.utils.data import DataLoader
import torch

from rsip.src.utils.probabilistic import group_random_partition
from rsip.src.utils.pytorch import MapDataset
from rsip.src.utils.data_manager import DataManager
from rsip.src.utils.io import read_scans
from rsip.src.utils.case_lists import normalize_case_id

from .patterns import CASE_ID, AUG, SERIES, TRAIN_CONTEXT_IMG_PATTERN, TRAIN_FINE_MASK_PATTERN, TRAIN_PLEURA_EDGE_DISTANCE_MAP_PATTERN, TRAIN_PLEURA_SIGNED_EDT_DISTANCE_MAP_PATTERN, TRAIN_AIRWAY_SIGNED_EDT_DISTANCE_MAP_PATTERN, TRAIN_VESSEL_SIGNED_EDT_DISTANCE_MAP_PATTERN
from .keys import IMG, CONTEXT_IMG, TRUE_SEG_INDICES, AFFINE, SAMPLE_LABEL_WEIGHTS, FINE_STRUCTURE_MASK, PLEURA_EDGE_DISTANCE_MAP, PLEURA_SIGNED_EDT_DISTANCE_MAP, AIRWAY_SIGNED_EDT_DISTANCE_MAP, VESSEL_SIGNED_EDT_DISTANCE_MAP
from .prepared_cache import require_prepared_cache_kind


class SegmentationDataModule(LightningDataModule):
    def __init__(self, src_directory: StrPath, src_parameters: Mapping[str, Any], src_patterns: Tuple[str, ...],
                 *, train_ratio: Optional[float] = None, use_offline_augs: bool = False, max_num_train_cases: Optional[int] = None,
                 training_cases: Optional[Set[str]] = None, validation_cases: Optional[Set[str]] = None,
                 forbidden_case_ids: Optional[Set[str]] = None, num_workers: Optional[int] = None):
        super().__init__()

        for name, cases in {'training_cases': training_cases, 'validation_cases': validation_cases}.items():
            if cases:
                raise ValueError(f'Expected {name} to be empty, got {cases}.')

        self._manager = DataManager().add_src(src_directory, src_patterns, src_parameters)
        self._train_ratio = train_ratio
        self._src_patterns = tuple(src_patterns)
        self._use_offline_augs = use_offline_augs
        self._max_num_train_cases = max_num_train_cases if max_num_train_cases is not None else float('inf')
        self._training_cases = (set() if training_cases is None else training_cases)
        self._validation_cases = (set() if validation_cases is None else validation_cases)
        self._forbidden_case_ids = {normalize_case_id(case_id) for case_id in forbidden_case_ids} if forbidden_case_ids else set()
        self._num_workers = num_workers
        target_segmentation_fnames = src_parameters.get('target_segmentation_fnames') or src_parameters.get('segmentation_fnames', [])
        self._num_output_channels = len(target_segmentation_fnames) + 1
        self._case_weight_mapping = self._load_case_weight_mapping(src_parameters)

    def setup(self, stage: str):
        assert stage in {'fit', 'predict'}, f'{stage = }'
        require_prepared_cache_kind(
            self._manager.src_directories[0], 'segmentation', allow_legacy_segmentation=True)

        records = self._manager.discover_src_paths()

        if stage == 'fit' and self._forbidden_case_ids:
            record_case_ids = {normalize_case_id(attributes[CASE_ID]): attributes[CASE_ID] for attributes, _ in records}
            overlapping_cases = set(record_case_ids) & self._forbidden_case_ids
            if overlapping_cases:
                overlap_str = ', '.join(sorted(record_case_ids[case_id] for case_id in overlapping_cases))
                raise ValueError(
                    'Test cases found inside the prepared training patches: '
                    f'{overlap_str}. Remove these cases or regenerate the dataset '
                    'without them to avoid leaking evaluation data into training.'
                )

        if stage == 'fit':
            if self._train_ratio is None:
                raise TypeError('Trying to split to train/val but train_ratio was not set.')

            # Split to train/val
            case_ids = [attributes[CASE_ID] for attributes, _ in records]
            training_list = group_random_partition(case_ids, self._train_ratio, seed=42)  # TODO check why `seed` does not seem to have an effect
            self._training_samples, self._validation_samples = [], []

            for (attributes, filenames), training in zip(records, training_list):
                # Unpack filenames: img, true_seg, and optionally fine_mask
                img_filename = filenames[0]
                true_seg_filename = filenames[1]
                optional_files = filenames[2:]
                optional_patterns = self._src_patterns[2:]
                
                offline_aug = (attributes[AUG] != 'no-aug')
                sample = {IMG: img_filename, TRUE_SEG_INDICES: true_seg_filename}

                for opt_file, pattern in zip(optional_files, optional_patterns):
                    if opt_file is None:
                        continue
                    if pattern == TRAIN_CONTEXT_IMG_PATTERN:
                        sample[CONTEXT_IMG] = opt_file
                    elif pattern == TRAIN_FINE_MASK_PATTERN:
                        sample[FINE_STRUCTURE_MASK] = opt_file
                    elif pattern == TRAIN_PLEURA_EDGE_DISTANCE_MAP_PATTERN:
                        sample[PLEURA_EDGE_DISTANCE_MAP] = opt_file
                    elif pattern == TRAIN_PLEURA_SIGNED_EDT_DISTANCE_MAP_PATTERN:
                        sample[PLEURA_SIGNED_EDT_DISTANCE_MAP] = opt_file
                    elif pattern == TRAIN_AIRWAY_SIGNED_EDT_DISTANCE_MAP_PATTERN:
                        sample[AIRWAY_SIGNED_EDT_DISTANCE_MAP] = opt_file
                    elif pattern == TRAIN_VESSEL_SIGNED_EDT_DISTANCE_MAP_PATTERN:
                        sample[VESSEL_SIGNED_EDT_DISTANCE_MAP] = opt_file
                        
                sample[SAMPLE_LABEL_WEIGHTS] = attributes[CASE_ID]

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
        dataset = MapDataset(data, transform=partial(self._read_scans_with_metadata, affine_key=AFFINE))
        num_workers = (multiprocessing.cpu_count() - 1) if self._num_workers is None else self._num_workers
        return DataLoader(dataset, batch_size=1, num_workers=num_workers, **kwargs)

    def _read_scans_with_metadata(self, sample, *, affine_key: str):
        """Read the volumes for a single patch and reattach sample-level metadata.

        The regular ``read_scans`` helper only returns tensors; here we also propagate the
        originating ``case_id`` (stored temporarily under ``SAMPLE_LABEL_WEIGHTS``) so the data
        loader can inject the precomputed label-weight vector into each batch before it reaches the
        Lightning module.
        """
        case_id = sample.pop(SAMPLE_LABEL_WEIGHTS, None)
        result = read_scans(sample, affine_key=affine_key)

        if case_id is not None:
            if (weights := self._lookup_case_weights(case_id)) is not None:
                result[SAMPLE_LABEL_WEIGHTS] = weights

        return result

    def _load_case_weight_mapping(self, src_parameters: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
        """Read ``class-weights.json`` from disk and validate every entry.

        The mapping is generated during ``scripts/models/prepare.py``. We resolve the configured file
        relative to the first source directory, load it as JSON, and make sure each case provides a
        1D vector whose length matches the model's output channels.
        """
        filename = src_parameters.get('sample_weights_fname')
        if not filename:
            return {}

        root_candidates = self._manager.src_directories
        if not root_candidates:
            return {}

        mapping_path = Path(root_candidates[0]) / filename
        if not mapping_path.is_file():
            raise FileNotFoundError(f'Sample weight mapping file {mapping_path} was not found. Run the prepare script first.')

        with mapping_path.open('rt') as fp:
            raw_mapping = json.load(fp)

        mapping: Dict[str, torch.Tensor] = {}
        for case_id, weights in raw_mapping.items():
            tensor = torch.as_tensor(weights, dtype=torch.float32)
            if tensor.ndim != 1 or tensor.numel() != self._num_output_channels:
                raise ValueError(f'Sample weight entry for case {case_id} has invalid shape {tuple(tensor.shape)}')
            mapping[normalize_case_id(case_id)] = tensor

        return mapping

    def _lookup_case_weights(self, case_id: str) -> Optional[torch.Tensor]:
        """Return the weight vector for ``case_id`` if one exists on disk."""
        if not self._case_weight_mapping:
            return None

        return self._case_weight_mapping.get(normalize_case_id(case_id))
