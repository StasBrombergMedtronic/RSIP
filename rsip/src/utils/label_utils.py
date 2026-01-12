from __future__ import annotations

from typing import Optional, Sequence, Union

KeywordArg = Union[str, Sequence[str]]


def _keywords_to_lower(keywords: KeywordArg) -> tuple[str, ...]:
    """Convert keyword(s) to lowercase tuple."""
    if isinstance(keywords, str):
        return (keywords.lower(),)
    return tuple(keyword.lower() for keyword in keywords)


def get_label_index_from_fnames(segmentation_fnames: Sequence[str],
                                 keywords: KeywordArg,
                                 background_offset: int = 1) -> Optional[int]:
    """Return the class index (offset by ``background_offset``) whose name contains any keyword."""
    lowered_keywords = _keywords_to_lower(keywords)

    for idx, name in enumerate(segmentation_fnames):
        name_lower = name.lower()
        if any(keyword in name_lower for keyword in lowered_keywords):
            return idx + background_offset

    return None
