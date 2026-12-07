from __future__ import annotations

from enum import Enum
from typing import Any
import json,copy

class ParamType(str, Enum):
    STR = "string"
    INT = "integer"
    FLOAT = "number"
    BOOL = "boolean"
    ARRAY = "array"
    OBJECT = "object"
    NULL = "null"


class Argument:

    def __init__(self, ty : ParamType | None, desc : str = "", req : bool = False,
            default : Any = None,
            inner_argument : Argument | Arguments | None = None,
            min_length : int | None = None,
            max_length : int | None = None,
            min_value : int | None = None,
            max_value : int | None = None,
            enum : list[Any] | None = None,
            ):
        self._name = ""
        self._is_required: bool = req
        self._type : ParamType | None = ty
        self._default : Any = default
        self._description = desc
        self._inner_argument: Argument | Arguments | None = inner_argument
        self._minimum: int | None = min_value
        self._maximum: int | None = max_value
        self._max_length: int | None = max_length
        self._min_length: int | None = min_length
        self._enum: list[Any] | None = enum
        # 做类型检查
        self.check_validity()

    @property
    def name(self) -> str:
        return self._name

    @name.setter
    def name(self, name: str) -> None:
        self._name = name

    @property
    def type(self) -> ParamType | None:
        return self._type

    @property
    def is_required(self) -> bool:
        return self._is_required

    @property
    def inner_argument(self) -> Argument | Arguments | None:
        return self._inner_argument

    @property
    def default(self) -> Any:
        return self._default

    @property
    def description(self) -> Any:
        return self._description

    @property
    def enum(self) -> list[Any] | None:
        return self._enum

    @property
    def minimum(self) -> int | None:
        return self._minimum

    @property
    def maximum(self) -> int | None:
        return self._maximum

    @property
    def max_length(self) -> int | None:
        return self._max_length

    @property
    def min_length(self) -> int | None:
        return self._min_length

    def check_validity(self) -> None:
        """
        用来校验 **Argument** 构造时传入参数的是否逻辑正确，是否与实际类型不匹配，enum 里面的类型是否一致
        """
        if self._minimum is not None and self._maximum is not None:
            if self._minimum > self._maximum:
                raise ValueError("min_value cannot exceed max_value")

        if self._min_length is not None and self._max_length is not None:
            if self._min_length > self._max_length:
                raise ValueError("min_length cannot exceed max_length")

        if self._min_length is not None and self._min_length < 0:
            raise ValueError("min_length cannot be negative")

        if self._max_length is not None and self._max_length < 0:
            raise ValueError("max_length cannot be negative")

        if self._type in (ParamType.ARRAY, ParamType.OBJECT) and self._inner_argument is None:
            raise TypeError(
                f"{self._name} of type {self._type.value} requires inner_argument"
            )

        if self._default is not None:
            self._validate_value(self._default)

        if self._enum is not None:
            if not isinstance(self._enum, list):
                raise TypeError("enum must be a list")
            if not self._enum:
                raise ValueError("enum cannot be empty")

            if self._type is None:
                enum_types = {self._infer_param_type(item) for item in self._enum}
                if len(enum_types) == 1:
                    inferred = enum_types.pop()
                    if inferred is not None:
                        self._type = inferred
                elif enum_types <= {ParamType.INT, ParamType.FLOAT}: # 集合子集校验
                    self._type = ParamType.FLOAT
            else:
                for item in self._enum:
                    if not self._value_matches_type(item, self._type): #type:ignore
                        raise TypeError(
                            f"enum value {item!r} does not match argument {self._name}"
                        )

    @staticmethod
    def _infer_param_type(value: Any) -> ParamType | None:
        if value is None:
            return ParamType.NULL
        if type(value) is bool:
            return ParamType.BOOL
        if type(value) is int:
            return ParamType.INT
        if type(value) is float:
            return ParamType.FLOAT
        if isinstance(value, str):
            return ParamType.STR
        if isinstance(value, list):
            return ParamType.ARRAY
        if isinstance(value, dict):
            return ParamType.OBJECT
        return None

    @staticmethod
    def _value_matches_type(value: Any, param_type: ParamType) -> bool:
        match param_type:
            case ParamType.STR:
                return isinstance(value, str)
            case ParamType.INT:
                return type(value) is int
            case ParamType.FLOAT:
                return type(value) in (int, float)
            case ParamType.BOOL:
                return type(value) is bool
            case ParamType.ARRAY:
                return isinstance(value, list)
            case ParamType.OBJECT:
                return isinstance(value, dict)
            case ParamType.NULL:
                return value is None


    def validate_value(self, value: Any) -> None:
        if self._type is None:
            if self._enum is not None and not self._enum_contains(value):
                raise ValueError(f"{self._name} must be one of {self._enum}")
            return

        self._validate_value(value)

    def _validate_value(self, value: Any) -> None:

        if not self._value_matches_type(value, self._type): #type:ignore
            raise TypeError(f"{self._name} must be {self._type.value}") #type:ignore

        if self._enum is not None and not self._enum_contains(value):
            raise ValueError(f"{self._name} must be one of {self._enum}")

        if self._type == ParamType.STR:
            if self._min_length is not None and len(value) < self._min_length:
                raise ValueError(f"{self._name} is shorter than min_length")
            if self._max_length is not None and len(value) > self._max_length:
                raise ValueError(f"{self._name} is longer than max_length")

        elif self._type == ParamType.ARRAY:
            if self._min_length is not None and len(value) < self._min_length:
                raise ValueError(f"{self._name} has too few items")
            if self._max_length is not None and len(value) > self._max_length:
                raise ValueError(f"{self._name} has too many items")
            if self._inner_argument is not None:
                for item in value:
                    if isinstance(self._inner_argument, Arguments):
                        self._inner_argument.validate(item)
                    else:
                        self._inner_argument.validate_value(item)

        elif self._type == ParamType.OBJECT:
            if self._inner_argument is not None:
                if not isinstance(self._inner_argument, Arguments):
                    raise TypeError(
                        f"{self._name} object inner_argument must be Arguments"
                    )
                self._inner_argument.validate(value)

        if self._type in (ParamType.INT, ParamType.FLOAT):
            if self._minimum is not None and value < self._minimum:
                raise ValueError(f"{self._name} is below the minimum")
            if self._maximum is not None and value > self._maximum:
                raise ValueError(f"{self._name} is above the maximum")


    def _enum_contains(self, value: Any) -> bool:

        if self._type == ParamType.FLOAT:
            return any(
                type(enum_value) in (int, float)
                and value == enum_value
                for enum_value in self._enum or []
            )
        if self._type in (ParamType.INT, ParamType.STR, ParamType.BOOL, ParamType.NULL):
            return any(
                type(value) is type(enum_value) and value == enum_value
                for enum_value in self._enum or []
            )
        for enum_value in self._enum or []:
            if type(value) is type(enum_value) and value == enum_value:
                return True

        return False

class Arguments:

    # 基类自己没有声明式字段；子类由 __init_subclass__ 覆盖这个属性。
    # 没有它，直接实例化基类 Args(...) 时 type(self)._declared_fields 会 AttributeError。
    _declared_fields : dict[str, Argument] = {}

    def __init_subclass__(cls,**kwargs):
        super().__init_subclass__(**kwargs)
        fields = {}
        # 沿 MRO 反向合并 → 子类同名字段自然覆盖父类，支持跨类继承扩展。cls.__mro__ [当前类，父类，祖先类...,object]
        for base in reversed(cls.__mro__):
            for key, value in vars(base).items(): # vars(类) == 类.__dict__，拿到当前类的直接属性和方法
                if isinstance(value, Argument):
                    fields[key] = value
        cls._declared_fields = fields

    def __init__(self,**overrides : Argument):
        # 也可以使用 deepcopy()
        merged = {k: copy.copy(v) for k, v in getattr(type(self), "_declared_fields", {}).items()}
        merged.update(overrides)  # 实例 kwarg 覆盖类声明

        for key, arg in merged.items():
            if isinstance(arg, Argument):
                arg.name = key  # 自动把 key 赋给 name

        self._params_dict : dict[str, Argument] = merged

        for name, argument in self._params_dict.items():
            if not isinstance(argument, Argument):
                raise TypeError(f"{name} must be an Argument")

        self._required_params, self._optional_params = self._collect_required_params()
        self._required_params:list[str]
        self._optional_params:list[str]
        self._params_constraint: dict[str, Any] = {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        }

    @property
    def required_params(self) -> list[str]:
        return self._required_params

    def model_json_schema(self) -> dict[str, Any]:
        # _params_dict 是 [参数名字, argument]
        for name, arg in self._params_dict.items():
            prop = self._format_property(arg)
            # update 里面不能使用 name = prop,与内置的形参冲突
            self._params_constraint.get("properties", {}).update({name : prop})

        self._params_constraint.update({"required": self._required_params})

        return self._params_constraint

    def _collect_required_params(self) -> tuple[list[str],list[str]]:
        tmp_required_list : list[str] = []
        tmp_optional_list : list[str] = []
        for name, arg in self._params_dict.items():
            if arg.is_required:
                tmp_required_list.append(name)
            else:
                tmp_optional_list.append(name)

        return tmp_required_list, tmp_optional_list

    def validate(self, values: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(values, dict):
            raise TypeError("Arguments must be a JSON object")

        unknown = set(values) - set(self._params_dict) # 判断参数个数是否大于定义的个数
        if unknown:
            raise ValueError(f"Unexpected arguments: {sorted(unknown)}")
        # 这里做浅拷贝，并没有多此一举，因为传入的参数里面会有带默认值的就会导致个数少于标准参数，但是又不能直接操作原对象
        validated = dict(values)
        for name, argument in self._params_dict.items():
            if name not in validated:
                if argument.is_required:
                    raise ValueError(f"Missing required argument: {name}")
                if argument.default is not None:
                    validated[name] = argument.default

        for name, value in validated.items():
            self._params_dict[name].validate_value(value)

        return validated

    def _format_property(self,arg: Argument | Arguments | None) -> dict[str, Any]:
        prop = {}
        if not arg:
            return {}

        if isinstance(arg, Arguments):
            # 说明这个是 Object 对象,要收集里面的所有信息
            return arg.model_json_schema()

        arg_type = arg.type
        if arg_type == ParamType.ARRAY:
            prop["type"] = "array"
            inner_arg = arg.inner_argument
            if inner_arg is not None:
                prop["items"] = self._format_property(inner_arg)

        elif arg_type == ParamType.OBJECT:
            prop["type"] = "object"
            inner_arg : Arguments = arg.inner_argument #type:ignore
            if not inner_arg:
                return {}
            if not isinstance(inner_arg, Arguments):
                return {}
            object_schema = inner_arg.model_json_schema()
            prop["properties"] = object_schema["properties"]
            prop["additionalProperties"] = object_schema["additionalProperties"]
            prop["required"] = object_schema["required"]

        else :
            # string / integer / number / boolean 基础类型
            if arg_type is None:
                prop.pop("type", None)
            else:
                prop["type"] = arg_type.value

        # 在这里追加 description、enum、minimum、maximum 等约束
        if arg.description:
            prop["description"] = arg.description
        if arg.enum is not None:
            prop["enum"] = arg.enum
            if arg_type:
                prop["type"] = arg_type.value
        if arg.default is not None:
            prop["default"] = arg.default
        if arg.min_length is not None:
            prop["minItems" if arg_type == ParamType.ARRAY else "minLength"] = arg.min_length
        if arg.max_length is not None:
            prop["maxItems" if arg_type == ParamType.ARRAY else "maxLength"] = arg.max_length
        if arg.minimum is not None:
            prop["minimum"] = arg.minimum
        if arg.maximum is not None:
            prop["maximum"] = arg.maximum

        return prop

    def to_json(self,indent : int = 2) -> str:
        return json.dumps(self.model_json_schema(), indent=indent, ensure_ascii=False)


def Field(ty : ParamType, desc, req=False, **kwargs) -> Argument:
    return Argument(ty, desc, req, **kwargs)