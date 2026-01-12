from enum import Enum
from pathlib import Path

TEST_CASES_FOR_CLEARML_FILENAME = Path(__file__).parents[1].joinpath('data', 'test_cases_for_clearml.txt').resolve(strict=True)

ROI = 'roi'
MAIN = 'main'
ROI_CONFIG_FILENAME = Path(__file__).parents[1].joinpath('config', ROI).with_suffix('.json').resolve(strict=True)
MAIN_CONFIG_FILENAME = Path(__file__).parents[1].joinpath('config', MAIN).with_suffix('.json').resolve(strict=True)


class NetType(str, Enum):
	DYN_UNET = 'dynunet'
	MED_NEXT = 'mednext'
	UNEXT = 'unext'
	UNEXT_SMALL = 'unext_s'


