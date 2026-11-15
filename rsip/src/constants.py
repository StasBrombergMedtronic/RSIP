from enum import Enum
from pathlib import Path

TUNING_SET_CASES_FILENAME = Path(__file__).parents[1].joinpath('data', 'tuning_set_200.csv').resolve(strict=True)
TUNING_CASES_FOR_CLEARML_FILENAME = Path(__file__).parents[1].joinpath('data', 'tuning_cases_for_clearml.txt').resolve(strict=True)

MAIN = 'main'
MAIN_CONFIG_FILENAME = Path(__file__).parents[1].joinpath('config', MAIN).with_suffix('.json').resolve(strict=True)


class NetType(str, Enum):
	DYN_UNET = 'dynunet'
	MED_NEXT = 'mednext'
	UNEXT = 'unext'
	UNEXT_SMALL = 'unext_s'
	CPM_NET_V2 = 'cpmnetv2'
