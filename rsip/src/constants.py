from pathlib import Path


TEST_SET_FILENAME = Path(__file__).parents[1].joinpath('data', 'test-set.txt').resolve(strict=True)

ROI = 'roi'
MAIN = 'main'
ROI_CONFIG_FILENAME = Path(__file__).parents[1].joinpath('config', ROI).with_suffix('.json').resolve(strict=True)
MAIN_CONFIG_FILENAME = Path(__file__).parents[1].joinpath('config', MAIN).with_suffix('.json').resolve(strict=True)
