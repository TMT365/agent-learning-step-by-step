"""
离线验证两个真实工具：
  - 用假响应替掉网络调用，检查返回结构（dict / list）与错误分类
  - 不发任何真实网络请求（当前环境外网不通，会卡住）
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.function_call.tool import tool_manager
from src.function_call.tool import tools as tools_mod
from src.function_call.errors import ToolExecutionError

FAILED = []


def check(name, cond, extra=""):
    print(("PASS  " if cond else "FAIL  ") + name + (f"   | {extra}" if extra else ""))
    if not cond:
        FAILED.append(name)


# ---------- 1. get_latitude_and_longitude：返回 dict ----------
class FakeResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {
            "results": [
                {"latitude": 39.9042, "longitude": 116.4074, "name": "Beijing", "country": "China"},
                {"latitude": 39.1, "longitude": 116.2, "name": "Other", "country": "China"},
            ]
        }


calls = {}


def fake_get(url, params=None, **kwargs):
    calls["url"] = url
    calls["params"] = params
    return FakeResponse()


orig_get = tools_mod.requests.get
tools_mod.requests.get = fake_get
try:
    out = tool_manager.execute("get_latitude_and_longitude", {"name": "Beijing"})
    data = json.loads(out)
    check("geo 返回 JSON 对象", isinstance(data, dict), out)
    check("geo 带标签而不是裸数组",
          data.get("latitude") == 39.9042 and data.get("longitude") == 116.4074 and data.get("name") == "Beijing",
          out)
    check("geo 用的是第一条结果", "Other" not in out, out)
    check("geo 请求参数正确", calls["params"].get("name") == "Beijing", str(calls["params"]))
finally:
    tools_mod.requests.get = orig_get

# ---------- 2. geo 查不到 → 工具抛错 → execute 包成 ToolExecutionError ----------
class EmptyResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {"results": []}


tools_mod.requests.get = lambda url, params=None, **kw: EmptyResponse()
try:
    tool_manager.execute("get_latitude_and_longitude", {"name": "不存在的城市xyz"})
    check("geo 查不到 → ToolExecutionError", False)
except ToolExecutionError as e:
    check("geo 查不到 → ToolExecutionError", True, str(e))
except Exception as e:  # noqa: BLE001
    check("geo 查不到 → ToolExecutionError", False, f"抛的是 {type(e).__name__}: {e}")
finally:
    tools_mod.requests.get = orig_get

# ---------- 3. geo 网络异常 → ToolExecutionError ----------
def boom_get(url, params=None, **kw):
    raise ConnectionError("network down")


tools_mod.requests.get = boom_get
try:
    tool_manager.execute("get_latitude_and_longitude", {"name": "Beijing"})
    check("geo 网络异常 → ToolExecutionError", False)
except ToolExecutionError as e:
    check("geo 网络异常 → ToolExecutionError", True, str(e))
except Exception as e:  # noqa: BLE001
    check("geo 网络异常 → ToolExecutionError", False, f"抛的是 {type(e).__name__}: {e}")
finally:
    tools_mod.requests.get = orig_get

# ---------- 4. get_weather：返回 list（不再内部 dumps） ----------
class FakeCurrent:
    def __init__(self, values):
        self._values = values

    def Variables(self, i):
        return type("V", (), {"Value": staticmethod(lambda: self._values[i])})()

    def Time(self):
        return 1767225600  # 2026-01-01T00:00:00Z


class FakeResponseW:
    def Current(self):
        return FakeCurrent([12.3])

    def Latitude(self):
        return 39.9042

    def Longitude(self):
        return 116.4074

    def Elevation(self):
        return 44.0

    def UtcOffsetSeconds(self):
        return 28800


class FakeOpenMeteoClient:
    def __init__(self, session=None):
        pass

    def weather_api(self, url, params=None):
        return [FakeResponseW()]


orig_client = tools_mod.openmeteo_requests.Client
tools_mod.openmeteo_requests.Client = FakeOpenMeteoClient
try:
    out = tool_manager.execute(
        "get_weather",
        {"latitude": [39.9042], "longitude": [116.4074], "current": ["temperature_2m"]},
    )
    data = json.loads(out)
    check("weather 返回 JSON 数组", isinstance(data, list), out)
    check("weather 每项含坐标与当前读数",
          data and "latitude" in data[0] and "Current" in data[0], out)
    check("weather 输出没有二次编码", '\\"' not in out, out)
except Exception as e:  # noqa: BLE001
    check("weather 正常路径", False, f"{type(e).__name__}: {e}")
finally:
    tools_mod.openmeteo_requests.Client = orig_client

print()
print("结果：" + ("全部通过 ✅" if not FAILED else f"有 {len(FAILED)} 项失败 ❌ -> {FAILED}"))
sys.exit(1 if FAILED else 0)
