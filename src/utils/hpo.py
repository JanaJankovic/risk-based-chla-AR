from dataclasses import is_dataclass, replace, fields
from typing import Any, get_args, get_origin, Union


def _unwrap_optional(t):
    origin = get_origin(t)
    if origin is Union:
        args = [a for a in get_args(t) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return t


def _default_for_type(t):
    t = _unwrap_optional(t)

    if t is dict or get_origin(t) is dict:
        return {}
    if t is list or get_origin(t) is list:
        return []
    if is_dataclass(t):  # t is a dataclass class
        return t()  # relies on default_factory/defaults inside that dataclass
    return None


def _field_type(dc, name: str):
    for f in fields(dc):
        if f.name == name:
            return f.type
    return None


def set_nested(obj: Any, key: str, value: Any) -> Any:
    parts = key.split(".")
    head = parts[0]
    tail = ".".join(parts[1:]) if len(parts) > 1 else ""

    # leaf
    if not tail:
        if is_dataclass(obj):
            return replace(obj, **{head: value})
        if isinstance(obj, dict):
            out = dict(obj)
            out[head] = value
            return out
        raise TypeError(f"Cannot set '{head}' on {type(obj)}")

    # recurse into dataclass
    if is_dataclass(obj):
        sub = getattr(obj, head)

        if sub is None:
            ft = _field_type(obj, head)
            sub = _default_for_type(ft)
            if sub is None:
                raise TypeError(
                    f"Cannot descend into '{head}': field is None and no default constructible type."
                )

        sub2 = set_nested(sub, tail, value)
        return replace(obj, **{head: sub2})

    # recurse into dict
    if isinstance(obj, dict):
        sub = obj.get(head)
        if sub is None:
            sub = {}
        sub2 = set_nested(sub, tail, value)
        out = dict(obj)
        out[head] = sub2
        return out

    raise TypeError(f"Cannot descend into '{head}' on {type(obj)}")
