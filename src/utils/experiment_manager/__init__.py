from enum import Enum

from .clear_ml import ClearMLExperiment  # noqa: F401
from .protocol import Experiment  # noqa: F401
from .local import LocalExperiment  # noqa: F401


class ExperimentManager(str, Enum):
    LOCAL = "local"
    CLEARML = "clearml"
