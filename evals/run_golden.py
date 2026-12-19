#!/usr/bin/env python
"""
Golden Set 运行器 —— 离线、确定性、不花钱。

跑法（在项目根目录）：
    python evals/run_golden.py
    python evals/run_golden.py -v            # 失败时打印 agent 的完整日志
    python evals/run_golden.py --file evals/golden_set.yaml

原理：
  * 用 ScriptedLLM 顶替真实 LLM，按 golden_set.yaml 里的 script 回放模型的每一轮动作；
  * 用脚本化的假实现顶替真实工具的**实现**（schema 不变，所以参数校验是真的在跑），
    于是既不联网，也不会因为外网不通而假失败；
  * 用 checker 判定：工具调用序列 / 参数 / 最终答案 / 错误分类。

测的是「代码逻辑对不对」，不是「模型聪不聪明」。
测「模型聪不聪明」需要真模型 + 联网，属于另一套 case（见 evals/README.md）。
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import yaml

# 保证从任意目录执行都能 import 到项目里的 src 包
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import FunctionCall  # noqa: E402
from src.tools.tool import tool_manager  # noqa: E402

DEFAULT_FILE = ROOT / "evals" / "golden_set.yaml"

EXCEPTION_TYPES: dict[str, type[Exception]] = {
    "RuntimeError": RuntimeError,
    "LookupError": LookupError,
    "ValueError": ValueError,
    "KeyError": KeyError,
    "TypeError": TypeError,
    "Exception": Exception,
}


# --------------------------------------------------------------------------
# 假 LLM：按 script 回放
# --------------------------------------------------------------------------
class ScriptedLLM:
    """顶替 src.llm.LLM，按脚本回放工具调用 / 最终回答。

    只实现 FunctionCall 用到的两个东西：
      * think_stream(chat_history) -> 生成器，产出文本片段
      * tools_call                -> 本轮模型发起的工具调用列表
    """

    def __init__(self, script: list[dict[str, Any]]):
        self._script = script
        self._index = 0
        self.tools_call: list[dict[str, Any]] = []
        # 模型实际发起过的工具调用（用来做 checker）
        self.calls: list[dict[str, Any]] = []

    def think_stream(self, chat_history: list[dict[str, Any]], temperature: float = 0,tools_call_option=False, on_retry=None):
        step = self._script[self._index] if self._index < len(self._script) else {"answer": ""}
        self._index += 1

        call = step.get("call")
        if call:
            name = call["name"]
            args = call.get("args", {}) or {}
            self.calls.append({"name": name, "args": args})
            self.tools_call = [
                {
                    "id": f"call_{self._index}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(args, ensure_ascii=False),
                    },
                }
            ]
            yield ""
            return

        self.tools_call = []
        yield step.get("answer", "")


# --------------------------------------------------------------------------
# 假工具：schema 不变，实现换成脚本里的返回值
# --------------------------------------------------------------------------
def _specs_by_tool(case: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """把 script 里的调用按工具名分组，保持出现顺序。"""
    specs: dict[str, list[dict[str, Any]]] = {}
    for step in case.get("script", []):
        call = step.get("call")
        if not call:
            continue
        specs.setdefault(call["name"], []).append(step)
    return specs


def _pick_spec(specs: list[dict[str, Any]], actual_args: dict[str, Any]) -> dict[str, Any]:
    """按参数挑出最贴切的一条 spec。

    规则：spec.args 的每个键都要在 actual_args 里存在且相等；
    在所有候选里取「键最多」的那条（最具体）。
    """
    candidates = []
    for spec in specs:
        expected = (spec.get("call") or {}).get("args", {}) or {}
        if not expected:
            candidates.append(spec)
            continue
        if all(actual_args.get(k) == v for k, v in expected.items()):
            candidates.append(spec)
    if not candidates:
        return specs[0]
    return max(candidates, key=lambda s: len(((s.get("call") or {}).get("args", {}) or {})))


def _make_stub(specs: list[dict[str, Any]]) -> Callable[[dict[str, Any]], Any]:
    def stub(param: dict[str, Any]) -> Any:
        spec = _pick_spec(specs, param)
        error = spec.get("error")
        if error:
            exc_type = EXCEPTION_TYPES.get(error.get("type", "Exception"), Exception)
            raise exc_type(error.get("message", "脚本化的工具错误"))
        return spec.get("returns", {})
    return stub


# --------------------------------------------------------------------------
# checker
# --------------------------------------------------------------------------
def _collect_error_types(agent: FunctionCall) -> list[str]:
    """从上下文里的 tool 消息中提取错误类型。"""
    types: list[str] = []
    for message in agent._context.context:
        if message.get("role") != "tool":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
            types.append(str(payload["error"].get("type", "")))
    return types


def check_case(case: dict[str, Any], agent: FunctionCall, llm: ScriptedLLM, answer: str) -> list[str]:
    """返回失败原因列表，空列表表示通过。"""
    expect = case.get("expect", {}) or {}
    failures: list[str] = []

    if "calls" in expect:
        expected_calls = list(expect["calls"] or [])
        actual_calls = [c["name"] for c in llm.calls]
        if expected_calls != actual_calls:
            failures.append(f"工具调用序列不符：期望 {expected_calls}，实际 {actual_calls}")

    if "call_args" in expect:
        for i, expected in enumerate(expect["call_args"] or []):
            if i >= len(llm.calls):
                failures.append(f"第 {i + 1} 次工具调用缺失，无法校验参数")
                continue
            actual = llm.calls[i]["args"] or {}
            for key, value in (expected or {}).items():
                if key not in actual:
                    failures.append(f"第 {i + 1} 次工具调用缺少参数 {key}（实际 {actual}）")
                elif actual[key] != value:
                    failures.append(f"第 {i + 1} 次工具调用参数 {key} 不符：期望 {value!r}，实际 {actual[key]!r}")

    if "error_types" in expect:
        expected_errors = list(expect["error_types"] or [])
        actual_errors = _collect_error_types(agent)
        if expected_errors != actual_errors:
            failures.append(f"错误类型序列不符：期望 {expected_errors}，实际 {actual_errors}")

    if "answer_contains" in expect:
        for fragment in expect["answer_contains"] or []:
            if fragment not in answer:
                failures.append(f"最终回答缺少片段 {fragment!r}（实际回答：{answer!r}）")

    if "answer_not_contains" in expect:
        for fragment in expect["answer_not_contains"] or []:
            if fragment in answer:
                failures.append(f"最终回答不应包含片段 {fragment!r}")

    return failures


# --------------------------------------------------------------------------
# 单条 case 执行
# --------------------------------------------------------------------------
async def run_case(case: dict[str, Any]) -> dict[str, Any]:
    script = case.get("script", []) or []
    llm = ScriptedLLM(script)
    agent = FunctionCall(llm, max_steps=max(5, len(script) + 1))

    # 用脚本返回值顶替工具实现（schema 不变 → 参数校验照常生效）
    specs = _specs_by_tool(case)
    original_funcs: dict[str, Any] = {}
    for name, tool_specs in specs.items():
        if name not in tool_manager._func_index:
            continue  # 故意调用不存在的工具 → 交给真实逻辑报 tool_not_found
        original_funcs[name] = tool_manager._func_index[name]
        tool_manager._func_index[name] = _make_stub(tool_specs)

    log = io.StringIO()
    cwd = os.getcwd()
    tmp_dir = tempfile.mkdtemp(prefix="golden_")
    try:
        # 切到临时目录：长期记忆会写 cwd/memory/memory.json，别污染仓库
        os.chdir(tmp_dir)
        with contextlib.redirect_stdout(log):
            answer = await agent.run(case.get("input", ""))
    except Exception as exc:  # agent 崩了也算失败
        answer = ""
        failures = [f"agent 执行抛异常：{type(exc).__name__}: {exc}"]
    else:
        failures = check_case(case, agent, llm, answer or "")
    finally:
        os.chdir(cwd)
        for name, func in original_funcs.items():
            tool_manager._func_index[name] = func

    return {
        "id": case.get("id", "<no-id>"),
        "desc": case.get("desc", ""),
        "ok": not failures,
        "failures": failures,
        "answer": answer,
        "calls": [c["name"] for c in llm.calls],
        "log": log.getvalue(),
    }


async def main() -> int:
    parser = argparse.ArgumentParser(description="运行 AI Agent golden set（离线）")
    parser.add_argument("--file", default=str(DEFAULT_FILE), help="golden set 文件路径")
    parser.add_argument("-v", "--verbose", action="store_true", help="失败时打印 agent 完整日志")
    args = parser.parse_args()

    path = Path(args.file)
    if not path.exists():
        print(f"[golden] 找不到文件: {path}")
        return 2

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cases = data.get("cases") or []
    if not cases:
        print("[golden] 文件里没有 cases")
        return 2

    print(f"[golden] 共 {len(cases)} 条 case，开始运行（离线，不联网）\n")

    results = []
    for case in cases:
        result = await run_case(case)
        results.append(result)
        mark = "PASS" if result["ok"] else "FAIL"
        print(f"  [{mark}] {result['id']}  {result['desc']}")
        for failure in result["failures"]:
            print(f"         - {failure}")
        if not result["ok"] and args.verbose:
            print("         --- agent 日志 ---")
            for line in result["log"].splitlines():
                print(f"         {line}")

    passed = sum(1 for r in results if r["ok"])
    total = len(results)
    print(f"\n[golden] 通过 {passed}/{total}  ({passed / total * 100:.1f}%)")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
