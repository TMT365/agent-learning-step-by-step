"""
All function-calling tools used in the LLMM are defined and registered via the ToolManager class

约定（与 src/function_call/errors.py 配套）：
  1. 工具函数只返回**原生 Python 对象**（dict / list / 数字），序列化由
     ToolManager.execute() 统一做 —— 避免"工具内部 dumps 一次、agent 层再 dumps 一次"。
  2. 工具内部**不吞异常**：失败就 raise，由 execute() 翻译成 ToolError 子类。
  3. docstring 里 'Args:' 之前的 '----' 分隔行不会进入 description（由 models.py 清洗）。
"""
from typing import Any, List, Dict
import openmeteo_requests
import requests
import requests_cache
from retry_requests import retry
import datetime,json
from src.function_call.argument import Args, Field,ParamType

from src.function_call.tool.models import tool_manager

# --------------------------------------------
# get_latitude_and_longitude
# --------------------------------------------
class GeoParams(Args):
    name = Field(ParamType.STR, req=True, desc="The name of the location. It must be English or Pinyin.")
    count = Field(ParamType.INT, req=False, desc="The number of search results to return.")
    format = Field(ParamType.STR, req=False, desc="By default, results are returned as JSON.")
    language = Field(ParamType.STR, req=False, desc="By default, results are returned in English.")

@tool_manager.register_tool(GeoParams())
def get_latitude_and_longitude(param : dict[str,Any]) -> dict[str, Any]:
    """
    Get the current geographic coordinates (latitude and longitude) of a place by name.

    Use this tool when the user asks about the location, coordinates, latitude or
    longitude of a city / place / address, or when another tool needs coordinates.
    Do NOT use it to answer questions about weather directly (use get_weather after it).
    ----
    Args:
        param (dict[str,Any]): A dictionary containing the detail location parameters.

            **It must include the following keys**:

            - "name" (str): The name of the location. It must be English or Pinyin.

            **Optional keys** (depending on your API):
                - "count" (int): The number of search results to return. Up to 100 results can be retrieved. Country and administrative-area filters are applied before the result limit. The default count is 10.
                - "format" (str): By default, results are returned as JSON.
                - "language" (str): Return translated results, if available, otherwise return english or the native location name. Lower-cased.

    Returns:
        dict: {"latitude": float, "longitude": float, "name": str, "country": str}
    """
    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {
        "name": param.get("name"),
        "count": param.get("count") or 10,
        "format": param.get("format") or "json",
        "language": param.get("language") or "en",
    }

    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        # 不吞异常：交给 execute() 翻译成 ToolExecutionError
        raise RuntimeError(f"Geocoding API 调用失败: {e}") from e

    if "results" not in data or len(data["results"]) == 0:
        raise LookupError(
            "No locations found. Please try converting the location name to English or Pinyin (e.g., 'Beijing')."
        )

    best_match = data["results"][0]
    return {
        "latitude": best_match["latitude"],
        "longitude": best_match["longitude"],
        "name": best_match.get("name", ""),
        "country": best_match.get("country", ""),
    }


# --------------------------------------------
# get_weather
# --------------------------------------------
# 注意：WEATHER_UNITS 必须在**模块级**。
# 之前它写在 WeatherParams 类体里，而 get_weather 是模块级函数，
# 运行时直接 NameError（weather 工具实际上是坏的）。
WEATHER_UNITS = {
    "weather_code": "",          # WMO 天气代码（整数，无常规物理单位）
    "wind_speed_10m": "km/h",    # 风速
    "wind_direction_10m": "°",   # 风向（度）
    "wind_gusts_10m": "km/h",    # 阵风风速
    "cloud_cover": "%",          # 云量
    "pressure_msl": "hPa",       # 海平面气压
    "surface_pressure": "hPa",   # 地表气压
    "rain": "mm",                # 降雨量
    "showers": "mm",             # 阵雨量
    "snowfall": "cm",            # 降雪量（注意：官方默认单位是 cm）
    "is_day": "",                # 1为白天，0为夜晚（标志位，无单位）
    "apparent_temperature": "°C",# 体感温度
    "relative_humidity_2m": "%", # 相对湿度
    "temperature_2m": "°C",      # 气温
    "precipitation": "mm"        # 总降水量
}


class WeatherParams(Args):
    # 必传参数
    latitude = Field(ParamType.ARRAY, req=True,desc="The latitude coordinates. Must be a list of floats (e.g., [39.9042, 31.2304]).",inner_argument=Field(ParamType.FLOAT, req=True, desc="The latitude coordinates"))
    longitude = Field(ParamType.ARRAY, req=True,desc="The longitude coordinates. Must be a list of floats (e.g., [116.4074, 121.4737]).",inner_argument=Field(ParamType.FLOAT, req=True, desc="The longitude coordinates"))

    CURRENT_ENUMS = [
        "weather_code", "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m",
        "cloud_cover", "pressure_msl", "surface_pressure", "rain", "showers",
        "snowfall", "is_day", "apparent_temperature", "relative_humidity_2m",
        "temperature_2m", "precipitation"
    ]

    current = Field(ParamType.ARRAY, req=True,desc=f"The specific weather variables to fetch. MUST be a plain JSON array. Allowed values: {', '.join(CURRENT_ENUMS)}", inner_argument=Field(ParamType.STR, req=True, desc="A weather variable name.",enum = CURRENT_ENUMS) )

@tool_manager.register_tool(WeatherParams())
def get_weather(param : dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Get the current (real-time) weather data for one or more locations by latitude/longitude.

    Use this tool when the user asks about the current temperature, wind, precipitation
    or other real-time weather conditions at a place.
    Do NOT use it for forecasts beyond today, historical weather or climate statistics.
    You MUST obtain the coordinates first with get_latitude_and_longitude.
    ----
    Args:
        param (dict[str, Any]): A dictionary containing the location parameters.

            **It must include the following keys**:

            - "latitude" (Array of float): The latitude of the location.
            - "longitude" (Array of float): The longitude of the location.
            - "current" (Array of str): The specific weather variables to fetch (e.g., "temperature_2m").

    Returns:
        list: One dict per location, containing the coordinates, local time and current readings.
    """

    # Setup the Open-Meteo API client with cache and retry on error
    cache_session = requests_cache.CachedSession('.cache', expire_after=60)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session) # type: ignore

    url = "https://api.open-meteo.com/v1/forecast"

    # 必填参数的缺失由 execute() 的 schema 校验拦截（InvalidArgumentsError），
    # 这里不再重复检查，否则会被误分类成"工具执行失败"。

    # 动态增加 current 的映射
    current_vars : List = param.get("current",[]) # 结果一定是 List

    responses = openmeteo.weather_api(url, params=param)

    answer_list : List[Dict[str,str]] = []

    # Process first location. Add a for-loop for multiple locations or weather models
    for response in responses:
        # 使用一个字典来接受返回的数据
        current_result: Dict[str, str] = {k: "" for k in current_vars}

        # Process current data. The order of variables needs to be the same as requested.
        current = response.Current()
        for i,var_name in enumerate(current_vars):
            val = current.Variables(i).Value()
            unit = WEATHER_UNITS.get(var_name, "")
            result_str = f"{val} {unit}"
            current_result[var_name] = result_str

        readable_time = datetime.datetime.fromtimestamp(current.Time(), datetime.timezone.utc)

        answer = {
            "latitude": f"{abs(response.Latitude()):.2f}°{'S' if response.Latitude() < 0 else 'N'}",
            "longitude": f"{abs(response.Longitude()):.2f}°{'W' if response.Longitude() < 0 else 'E'}",
            "Elevation": f"{response.Elevation()} m asl",
            "Timezone difference to GMT+0": f"{response.UtcOffsetSeconds()}s",
            "Current UTC time": f"{readable_time}",
            "Current Beijing time": f"{readable_time + datetime.timedelta(hours=8)}",
            "Current" : f"{current_result}",
        }

        answer_list.append(answer)

    # 返回原生对象，序列化交给 ToolManager.execute()（避免双重编码）
    return answer_list


# --------------------------------------------
# search (SerpAPI)
# --------------------------------------------
class SearchParams(Args):
    query = Field(ParamType.STR, req=True, desc="The search query. Use natural language or keywords. Write it in English for the best result.")
    num = Field(ParamType.INT, req=False, desc="How many organic results to return. Between 1 and 20. Default 5.")


def _serpapi_client():
    """构造 SerpAPI 客户端。

    单独抽成一个函数是为了**可测试**：测试用 monkeypatch 换掉它，
    就能离线验证解析逻辑，不用真的联网。

    延迟 import 的原因：没装 serpapi 的话，不应该让整个 tool 包 import 失败。
    """
    import os

    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.environ.get("SERPAPI_API_KEY")
    if not api_key:
        raise RuntimeError("未配置 SERPAPI_API_KEY，无法使用 search 工具")

    import serpapi

    return serpapi.Client(api_key=api_key)


def _extract_search_text(results: Any) -> str:
    """从 SerpAPI 的返回结果里提取可读文本。

    这里有个历史坑：SerpAPI 1.x 返回的 SerpResults 继承自 UserDict，
    `isinstance(results, dict)` 是 **False**。
    以前用 isinstance 判断合法性，合法返回被当成"非预期类型"挡在门外。
    所以这里用 `collections.abc.Mapping` 判断（UserDict 也是 Mapping）。
    """
    from collections.abc import Mapping

    if not isinstance(results, Mapping):
        raise RuntimeError(f"搜索接口返回了非预期的结果类型 {type(results).__name__}")

    # ① 接口自己报错（配额用完、限流……）——不能当成"没搜到"
    error = results.get("error")
    if error:
        raise RuntimeError(f"搜索接口返回错误: {error}")

    # ② answer_box：直接命中问题，通常是最准的一条
    answer_box = results.get("answer_box")
    if isinstance(answer_box, Mapping):
        for key in ("answer", "result", "snippet"):
            value = answer_box.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    # ③ answer_box_list：list[dict]，老代码用 "\n".join(list[dict]) 会 TypeError
    answer_box_list = results.get("answer_box_list")
    if isinstance(answer_box_list, list):
        answers: list[str] = []
        for item in answer_box_list:
            if not isinstance(item, Mapping):
                continue
            for key in ("answer", "result", "snippet"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    answers.append(value.strip())
                    break
        if answers:
            return "\n".join(answers)

    # ④ organic_results 兜底
    organic_results = results.get("organic_results")
    if isinstance(organic_results, list):
        lines: list[str] = []
        for item in organic_results:
            if not isinstance(item, Mapping):
                continue
            title = str(item.get("title") or "").strip()
            snippet = str(item.get("snippet") or "").strip()
            if title or snippet:
                lines.append(f"{title}: {snippet}".strip().strip(":").strip())
        if lines:
            return "\n".join(lines)

    raise LookupError("没有找到相关内容，请换个说法或者更具体的关键字再试一次")


@tool_manager.register_tool(SearchParams())
def search(param: dict[str, Any]) -> dict[str, Any]:
    """
    Search the web for up-to-date information and read the most relevant snippets.

    Use this tool when the user asks about facts you cannot know for sure:
    current events, prices, schedules, recent releases, or anything after your knowledge cutoff.
    Do NOT use it for questions that are already answered by reasoning or by the other tools.
    ----
    Args:
        param (dict[str,Any]): A dictionary containing the search parameters.

            **It must include the following keys**:

            - "query" (str): The search query. Write it in English for the best result.

            **Optional keys**:
                - "num" (int): How many organic results to return. Between 1 and 20. Default 5.

    Returns:
        dict: {"query": str, "answer": str}
    """
    client = _serpapi_client()

    params = {
        "q": param.get("query"),
        "engine": "google",
        "num": param.get("num") or 5,
    }

    try:
        results = client.search(params)
    except Exception as e:
        # 不吞异常：交给 execute() 翻译成 ToolExecutionError
        raise RuntimeError(f"搜索接口调用失败: {e}") from e

    return {
        "query": param.get("query"),
        "answer": _extract_search_text(results),
    }
