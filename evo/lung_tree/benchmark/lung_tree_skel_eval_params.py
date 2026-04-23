from dataclasses import dataclass


@dataclass
class LungTreeSkelEvalParams:
    dist_thresh_ratio: float = 0.4
    min_coverage_threshold: float = 1

    @classmethod
    def init_from_dict(cls, cfg: dict) -> 'LungTreeSkelEvalParams':
        return cls(
            dist_thresh_ratio=cfg.get('dist_thresh_ratio', 0.4),
            min_coverage_threshold=cfg.get('min_coverage_threshold', 1),
        )
