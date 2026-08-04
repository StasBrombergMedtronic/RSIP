from functools import partial
from typing import Annotated, Callable, Tuple, Type, TypeVar, Generic, Dict, Any, Optional, ParamSpec
from typing_extensions import Self
from importlib import import_module
import json
from pathlib import Path

from useful_types import StrPath
from pydantic import BaseModel, BeforeValidator, ConfigDict, PlainSerializer, WithJsonSchema


T = TypeVar('T')
R = TypeVar('R')
P = ParamSpec('P')


class ConfigBase(BaseModel, Generic[R]):
    model_config = ConfigDict(arbitrary_types_allowed=True, validate_default=True)

    @classmethod
    def from_path(cls: Type[T], path: StrPath, *, validation_context: Optional[Dict[str, Any]] = None, **kwargs: Any) -> T:
        with open(path, 'rt') as fp:
            obj = json.load(fp)

        _set_into_mapping(obj, **kwargs)

        return cls.model_validate(obj, context=validation_context)

    def to_path(self, path: StrPath) -> None:
        Path(path).parent.mkdir(exist_ok=True, parents=True)

        with open(path, 'wt') as fp:
            json.dump(self.model_dump(), fp, indent=4)

    def replace(self, *, validation_context: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Self:
        mapping = self.model_dump()
        _set_into_mapping(mapping, **kwargs)

        return self.__class__.model_validate(mapping, context=validation_context)


def _set_into_mapping(mapping, **other: Any) -> None:
    for fields, value in other.items():
        mapping_ = mapping
        *fields, name = fields.split('.')

        for field in fields:
            mapping_ = mapping_[field]

        mapping_[name] = value


def import_and_instantiate(x: Tuple[str, Any, Dict[str, Any]]) -> Tuple[str, Any, Dict[str, Any]]:
    module_name, name, kwargs = x

    if isinstance(name, str):
        module = import_module(module_name)
        cls = getattr(module, name)
        obj = cls(**kwargs)
    else:
        obj = name

    return module_name, obj, kwargs


def import_and_make_partial(x: Tuple[str, Any, Dict[str, Any]]) -> Tuple[str, Any, Dict[str, Any]]:
    module_name, name, kwargs = x

    if isinstance(name, str):
        module = import_module(module_name)
        func = getattr(module, name)
        func = partial(func, **kwargs)
    else:
        func = name

    return module_name, func, kwargs


DynamicObject = Annotated[Tuple[str, T, Dict[str, Any]],
                          BeforeValidator(import_and_instantiate),
                          PlainSerializer(lambda x: (x[0], x[1].__class__.__name__, x[2]), return_type=Tuple[str, str, Dict[str, Any]], when_used='always'),
                          WithJsonSchema({"type": "array",
                                          "prefixItems": [{"type": "string"}, {"type": "string"}, {"type": "object"}],
                                          "minItems": 3,
                                          "maxItems": 3})]


DynamicFunction = Annotated[Tuple[str, Callable[P, R], Dict[str, Any]],
                            BeforeValidator(import_and_make_partial),
                            PlainSerializer(lambda x: (x[0], x[1].func.__name__, x[2]), return_type=Tuple[str, str, Dict[str, Any]], when_used='always'),
                            WithJsonSchema({"type": "array",
                                            "prefixItems": [{"type": "string"}, {"type": "string"}, {"type": "object"}],
                                            "minItems": 3,
                                            "maxItems": 3})]
