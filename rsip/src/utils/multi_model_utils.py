from typing import List, Optional


def parse_experiment_name_csv(raw_value: Optional[str]) -> List[str]:
    """Parse a comma-separated experiment name string.

    Empty values are ignored. Legacy pipe-separated entries are rejected.
    """
    if not raw_value:
        return []

    names: List[str] = []
    for token in raw_value.split(','):
        name = token.strip()
        if not name:
            continue
        if '|' in name:
            raise ValueError(
                f'Invalid experiment name "{name}". Use comma-separated experiment names only.'
            )
        names.append(name)

    return names