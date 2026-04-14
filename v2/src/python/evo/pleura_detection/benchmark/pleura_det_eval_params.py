from dataclasses import dataclass


@dataclass
class PleuraDetEvalParams:

    @classmethod
    def init_from_dict(cls, cfg: dict) -> 'PleuraDetEvalParams':
        return cls()
