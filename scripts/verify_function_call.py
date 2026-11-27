"""
function_call 层改造后的自检脚本（不发网络请求也能跑完大部分断言）。

运行：
    cd /home/mt/code/Python/Agent
    /home/tmt/anaconda3/envs/Agent/bin/python scripts/verify_function_call.py
"""
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.function_call.tool import tool_manager
from src.function_call.argument import Args, Field, ParamType
from src.function_call.errors import (
    ToolError,
    ToolNotFoundError,
    InvalidArgumentsError,
    ToolExecutionError,
)

FAILED = []


def check(name, cond, extra=""):
    print(("PASS  " if cond else "FAIL  ") + name + (f"   | {extra}" if extra else ""))
    if not cond:
        FAILED.append(name)


print("=" * 70)
print("① description 清洗（'----' 与尾随空白必须被丢掉）")
print("=" * 70)
for tool in tool_manager.openai_tools:
    name = tool["function"]["name"]
    desc = tool["function"]["description"]
    print(f"--- {name} ---")
    print(repr(desc))
    check(f"{name}: description 不含 '----'", "----" not in desc)
    check(f"{name}: description 无首尾空白", desc == desc.strip())
    check(f"{name}: description 非空", bool(desc))

print()
print("=" * 70)
print("② schema")
print("=" * 70)
print(tool_manager.to_json("get_weather"))
print(tool_manager.to_json("get_latitude_and_longitude"))

print()
print("=" * 70)
print("③ 错误分类")
print("=" * 70)
try:
    tool_manager.execute("no_such_tool", {})
    check("tool_not_found", False)
except ToolNotFoundError as e:
    check("tool_not_found", e.kind == "tool_not_found", str(e))
except Exception as e:  # noqa: BLE001
    check("tool_not_found", False, f"抛的是 {type(e).__name__}: {e}")

try:
    tool_manager.execute("get_latitude_and_longitude", {})
    check("invalid_arguments（缺必填参数）", False)
except InvalidArgumentsError as e:
    check("invalid_arguments（缺必填参数）", e.kind == "invalid_arguments", str(e))
except Exception as e:  # noqa: BLE001
    check("invalid_arguments（缺必填参数）", False, f"抛的是 {type(e).__name__}: {e}")

try:
    tool_manager.execute("get_latitude_and_longitude", {"name": 123, "bogus": 1})
    check("invalid_arguments（类型错/未知参数）", False)
except InvalidArgumentsError as e:
    check("invalid_arguments（类型错/未知参数）", True, str(e))
except Exception as e:  # noqa: BLE001
    check("invalid_arguments（类型错/未知参数）", False, f"抛的是 {type(e).__name__}: {e}")


class BoomParams(Args):
    x = Field(ParamType.STR, req=True, desc="x")


@tool_manager.register_tool(BoomParams())
def boom_tool(param):
    """Always fails."""
    raise RuntimeError("boom")


try:
    tool_manager.execute("boom_tool", {"x": "1"})
    check("tool_execution_failed", False)
except ToolExecutionError as e:
    check("tool_execution_failed", e.kind == "tool_execution_failed", str(e))
except Exception as e:  # noqa: BLE001
    check("tool_execution_failed", False, f"抛的是 {type(e).__name__}: {e}")

print()
print("=" * 70)
print("④ 统一序列化（不能双重编码）")
print("=" * 70)


class RawParams(Args):
    y = Field(ParamType.STR, req=True, desc="y")


@tool_manager.register_tool(RawParams())
def raw_json_tool(param):
    """Returns an already-serialized JSON string."""
    return json.dumps({"hello": "世界"}, ensure_ascii=False)


class ObjParams(Args):
    z = Field(ParamType.STR, req=True, desc="z")


@tool_manager.register_tool(ObjParams())
def obj_tool(param):
    """Returns a plain dict."""
    return {"hello": "世界", "n": 1}


out = tool_manager.execute("raw_json_tool", {"y": "1"})
check("字符串结果原样透传（不二次编码）", out == '{"hello": "世界"}', out)
check("字符串结果没有出现转义引号（双重编码的特征）", '\\"' not in out, out)
out2 = tool_manager.execute("obj_tool", {"z": "1"})
check("原生对象由 execute 统一序列化", json.loads(out2) == {"hello": "世界", "n": 1}, out2)
check("输出是合法 JSON", isinstance(json.loads(out2), dict))

print()
print("=" * 70)
print("⑤ get_arguments / unregister")
print("=" * 70)
args = tool_manager.get_arguments("get_weather")
check(
    "get_arguments 返回 Arguments",
    args is not None and "latitude" in args.model_json_schema().get("properties", {}),
)
check("get_arguments(未知名) → None", tool_manager.get_arguments("nope") is None)
check("unregister 生效", tool_manager.unregister("boom_tool") and tool_manager.get_arguments("boom_tool") is None)
check("unregister 后不再可执行", "boom_tool" not in [t["function"]["name"] for t in tool_manager.openai_tools])

print()
print("=" * 70)
print("⑥ text 模式载荷解码")
print("=" * 70)
from src.agent.react import ReActAgent

p = ReActAgent._decode_tool_args("get_latitude_and_longitude", "Beijing")
check("裸字符串 → 第一个必填参数", p == {"name": "Beijing"}, p)
p2 = ReActAgent._decode_tool_args("get_weather", '{"latitude": [1.0], "longitude": [2.0], "current": ["temperature_2m"]}')
check("JSON 对象原样解析", p2 == {"latitude": [1.0], "longitude": [2.0], "current": ["temperature_2m"]}, p2)
p3 = ReActAgent._decode_tool_args("get_latitude_and_longitude", '"Beijing"')
check("带引号的裸字符串也能解", p3 == {"name": "Beijing"}, p3)
try:
    ReActAgent._decode_tool_args("get_weather", "{bad json")
    check("非法 JSON → ValueError", False)
except ValueError as e:  # noqa: BLE001
    check("非法 JSON → ValueError", True, str(e))

print()
print("=" * 70)
print("结果：" + ("全部通过 ✅" if not FAILED else f"有 {len(FAILED)} 项失败 ❌ -> {FAILED}"))
print("=" * 70)
sys.exit(1 if FAILED else 0)
