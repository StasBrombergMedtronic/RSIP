from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Sequence

from rsip.src.data.prepare import apply_lesions_rule, write_full_consensus, write_majority_consensus, write_overlap_nrrd
from rsip.src.utils.config_base import DynamicFunction


_DEFAULT_LESIONS_RULE_MODULE = 'rsip.src.data.prepare'
_LESION_RULE_ALIASES = {
	'majority_consensus': write_majority_consensus,
	'write_majority_consensus': write_majority_consensus,
	'full_consensus': write_full_consensus,
	'write_full_consensus': write_full_consensus,
	'overlap_nrrd': write_overlap_nrrd,
	'write_overlap_nrrd': write_overlap_nrrd,
}


def _normalize_lesions_rule(lesions_rule: str | DynamicFunction | None) -> Optional[DynamicFunction]:
	if lesions_rule is None:
		return None

	if isinstance(lesions_rule, str):
		rule_fn = _LESION_RULE_ALIASES.get(lesions_rule.strip().lower())
		if rule_fn is None:
			valid = ', '.join(sorted(_LESION_RULE_ALIASES))
			raise ValueError(f'Unknown lesions_rule "{lesions_rule}". Supported values: {valid}.')
		return _DEFAULT_LESIONS_RULE_MODULE, rule_fn, {}

	return lesions_rule


def apply_lesion_rule_on_root(root_cases_dir: Path,
							  lesions_rule: str | DynamicFunction | None = 'majority_consensus',
							  segmentation_fnames: Sequence[str] = ('lesions_seg.nii.gz',),
							  workers: int = 18) -> None:
	root_cases_dir = Path(root_cases_dir)
	if not root_cases_dir.is_dir():
		raise NotADirectoryError(f'root_cases_dir is not a directory: {root_cases_dir}')

	normalized_lesions_rule = _normalize_lesions_rule(lesions_rule)
	if not normalized_lesions_rule:
		logging.info('No lesions rule was provided; nothing to apply.')
		return

	case_dirs = _discover_case_dirs(root_cases_dir)
	skipped_count = 0
	_, lesions_rule_fn, _ = normalized_lesions_rule

	work_case_dirs = []
	for case_dir in case_dirs:
		if lesions_rule_fn is write_overlap_nrrd and not (case_dir / 'lesions_overlap.seg.nrrd').is_file():
			skipped_count += 1
			continue

		work_case_dirs.append(case_dir)

	applied_count = 0
	failed_count = 0
	max_workers = max(1, workers)
	total_count = len(work_case_dirs)
	print(
		f'Applying lesion rule to {total_count} case(s) with {max_workers} worker(s); '
		f'skipped {skipped_count} case(s) without overlap NRRD.',
		flush=True,
	)
	with ThreadPoolExecutor(max_workers=max_workers) as executor:
		futures = {
			executor.submit(_apply_lesions_rule_to_case, case_dir, segmentation_fnames, normalized_lesions_rule): case_dir
			for case_dir in work_case_dirs
		}
		for completed_count, future in enumerate(as_completed(futures), start=1):
			case_dir = futures[future]
			try:
				future.result()
			except Exception as exc:
				failed_count += 1
				logging.warning(f'Failed applying lesions rule for case {case_dir}: {exc}')
			else:
				applied_count += 1

			if completed_count == 1 or completed_count == total_count or completed_count % 10 == 0:
				print(
					f'Progress: {completed_count}/{total_count} completed '
					f'({applied_count} applied, {failed_count} failed).',
					flush=True,
				)

	print(f'Applied lesions rule on {applied_count} case(s); skipped {skipped_count} case(s); failed {failed_count} case(s).')


def _apply_lesions_rule_to_case(case_dir: Path,
								segmentation_fnames: Sequence[str],
								lesions_rule: DynamicFunction) -> None:
	true_seg_filenames = [case_dir / seg_fname for seg_fname in segmentation_fnames]
	apply_lesions_rule(
		true_seg_filenames=true_seg_filenames,
		segmentation_fnames=segmentation_fnames,
		lesions_rule=lesions_rule,
	)


def _discover_case_dirs(root_dir: Path) -> list[Path]:
	"""Return case directories from either a case root or a dataset database root."""
	root_dir = Path(root_dir)
	if _is_case_dir(root_dir):
		return [root_dir]

	case_dirs = [
		path
		for path in root_dir.rglob('*')
		if path.is_dir() and _is_case_dir(path)
	]
	return sorted(case_dirs)


def _is_case_dir(path: Path) -> bool:
	return (path / 'CT.nii.gz').is_file()


if __name__ == '__main__':
	root_database_dir = Path('/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii')
	apply_lesion_rule_on_root(root_database_dir, lesions_rule='write_overlap_nrrd')
