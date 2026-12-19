# pytest tests/test_function_call.py

from src.tools.argument import Arg,Args,ParamType,Field
from src.tools.tool import tool_manager, ToolManager
import pytest

# 1, 创建一个 ToolManger 全局实例

Location = Args(
    country=Field(ParamType.STR,"国家", True),
    province=Field(ParamType.STR,"省份", True),
    city=Field(ParamType.STR,"城市", False),
)

arg : Args = Args(
        name=Field(ParamType.STR,"Name",req=True),
        age=Field(ParamType.INT,"Age",req=True,min_value=12,max_value=99),
        height=Field(ParamType.INT,"Height"),
        weight=Field(ParamType.INT,"Weight"),
        sex=Field(ParamType.STR, req=True, desc="Select a certain gender from the list provided",enum=["male","female"]),
        location=Field(ParamType.OBJECT,"Location", inner_argument=Location),
    )

# 2. 定义几个函数
@tool_manager.register_tool(
    arg
)
def func1():
    """
    test func1
    :return:
    """
    pass

def test_location_schema_contains_nested_object():
    schema = arg.model_json_schema()
    location = schema["properties"]["location"]

    assert location["type"] == "object"
    assert location["properties"]["country"]["type"] == "string"
    assert location["properties"]["province"]["type"] == "string"
    assert location["properties"]["city"]["type"] == "string"
    assert location["required"] == ["country", "province"]
    assert location["additionalProperties"] is False

    print(tool_manager.to_json("func1"))


def test_validate_accepts_required_nested_object():
    values = arg.validate({
        "name": "张三",
        "age": 25,
        "sex": "male",
        "location": {
            "country": "中国",
            "province": "广东",
        },
    })

    assert values["location"]["province"] == "广东"


def test_validate_rejects_missing_required_argument():
    with pytest.raises(ValueError, match="Missing required argument: name"):
        arg.validate({
            "age": 25,
            "sex": "male",
            "location": {
                "country": "中国",
                "province": "广东",
            },
        })


def test_validate_rejects_missing_nested_required_argument():
    with pytest.raises(ValueError, match="Missing required argument: province"):
        arg.validate({
            "name": "张三",
            "age": 25,
            "sex": "male",
            "location": {
                "country": "中国",
            },
        })


def test_validate_rejects_unexpected_argument():
    with pytest.raises(ValueError, match="Unexpected arguments"):
        arg.validate({
            "name": "张三",
            "age": 25,
            "sex": "male",
            "location": {
                "country": "中国",
                "province": "广东",
            },
            "unknown": True,
        })


def test_validate_rejects_age_out_of_range():
    with pytest.raises(ValueError, match="age is below the minimum"):
        arg.validate({
            "name": "张三",
            "age": 11,
            "sex": "male",
            "location": {
                "country": "中国",
                "province": "广东",
            },
        })


def test_validate_rejects_enum_value_not_in_list():
    with pytest.raises(ValueError, match="sex must be one of"):
        arg.validate({
            "name": "张三",
            "age": 25,
            "sex": "other",
            "location": {
                "country": "中国",
                "province": "广东",
            },
        })


def test_validate_applies_defaults():
    arguments = Args(
        query=Arg(
            ty=ParamType.STR,
            req=False,
            default="北京天气",
        ),
    )

    assert arguments.validate({}) == {"query": "北京天气"}


def test_array_schema_uses_items_and_item_constraints():
    tags = Arg(
        ty=ParamType.ARRAY,
        inner_argument=Arg(
            ty=ParamType.STR,
            min_length=2,
            max_length=10,
        ),
        min_length=1,
        max_length=3,
    )
    arguments = Args(tags=tags)
    schema = arguments.model_json_schema()

    assert schema["properties"]["tags"]["type"] == "array"
    assert schema["properties"]["tags"]["items"]["type"] == "string"
    assert schema["properties"]["tags"]["minItems"] == 1
    assert schema["properties"]["tags"]["maxItems"] == 3
    assert arguments.validate({"tags": ["天气", "旅行"]}) == {
        "tags": ["天气", "旅行"],
    }


def test_array_validation_rejects_too_many_items():
    tags = Arg(
        ty=ParamType.ARRAY,
        inner_argument=Arg(ty=ParamType.STR),
        max_length=2,
    )
    arguments = Args(tags=tags)

    with pytest.raises(ValueError, match="too many items"):
        arguments.validate({"tags": ["one", "two", "three"]})


def test_array_of_objects_validates_nested_arguments():
    person = Args(
        name=Arg(ty=ParamType.STR, req=True),
        age=Arg(ty=ParamType.INT, req=True, min_value=0),
    )
    arguments = Args(
        people=Arg(
            ty=ParamType.ARRAY,
            req=True,
            inner_argument=person,
        ),
    )

    assert arguments.validate({
        "people": [
            {"name": "Alice", "age": 20},
            {"name": "Bob", "age": 30},
        ],
    })["people"][1]["name"] == "Bob"

    with pytest.raises(ValueError, match="Missing required argument: name"):
        arguments.validate({"people": [{"age": 20}]})


def test_argument_definition_rejects_inverted_range():
    with pytest.raises(ValueError, match="min_value cannot exceed max_value"):
        Arg(
            ty=ParamType.INT,
            min_value=100,
            max_value=10,
        )


def test_argument_definition_rejects_missing_nested_schema():
    with pytest.raises(TypeError, match="requires inner_argument"):
        Arg(ty=ParamType.OBJECT)


async def test_tool_manager_execute_validates_before_calling_function():
    manager = ToolManager()
    arguments = Args(
        q=Arg(ty=ParamType.STR, req=True, min_length=2),
    )

    # ⚠️ ToolManager 是**全局单例**，这里注册的工具会进入全局注册表，
    #    所以名字必须唯一（不能叫 "search"，会覆盖真的 search 工具），
    #    用完必须 unregister，否则会污染其它测试。
    @manager.register_tool(arguments)
    def stub_search(param: dict):
        """stub_search"""
        return f"结果:{param['q']}"

    try:
        assert await manager.execute("stub_search", {"q": "天气"}) == "结果:天气"

        with pytest.raises(ValueError, match="Missing required argument: q"):
            await manager.execute("stub_search", {})

        with pytest.raises(ValueError, match="q is shorter than min_length"):
            await manager.execute("stub_search", {"q": "天"})
    finally:
        manager.unregister("stub_search")


def test_tool_manager_register_tool_without_docstring():
    manager = ToolManager()
    arguments = Args(
        q=Arg(ty=ParamType.STR, req=True, min_length=2),
    )

    with pytest.raises(ValueError, match="Function 'stub_no_doc' must have a docstring. The docstring is used as the 'description' for OpenAI Function Calling.") :
        @manager.register_tool(arguments)
        def stub_no_doc(q):
            return f"结果:{q}"