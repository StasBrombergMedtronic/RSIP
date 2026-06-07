from typing import ClassVar
from pydantic import BaseModel


class BaseEvalResult(BaseModel):
    pretty_names: ClassVar[dict[str, str]] = None

    @classmethod
    def fields(cls) -> list[str]:
        return list(cls.model_fields.keys())

    @classmethod
    def headers(cls) -> list[str]:
        return [cls.pretty_names[f] for f in cls.fields()]
