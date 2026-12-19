"""把 golden set 接进 pytest，让它成为回归网的一部分。

单独跑：python evals/run_golden.py
在这里跑：python -m pytest tests/Agent/test_golden_set.py -q
"""
import importlib.util
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_FILE = ROOT / "evals" / "golden_set.yaml"


def _load_runner():
    """按路径加载 evals/run_golden.py（evals 不是 python 包，用 importlib 加载）。"""
    spec = importlib.util.spec_from_file_location(
        "golden_runner", ROOT / "evals" / "run_golden.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_cases():
    data = yaml.safe_load(GOLDEN_FILE.read_text(encoding="utf-8")) or {}
    return data.get("cases") or []


def test_golden_file_exists():
    assert GOLDEN_FILE.exists(), f"缺少 golden set 文件: {GOLDEN_FILE}"


def test_golden_cases_not_empty():
    cases = _load_cases()
    assert len(cases) >= 5, "golden set 至少要有 5 条 case，否则没有回归价值"


def test_golden_cases_have_expected_keys():
    for case in _load_cases():
        assert "id" in case, f"case 缺少 id: {case}"
        assert "input" in case, f"case {case['id']} 缺少 input"
        assert "script" in case, f"case {case['id']} 缺少 script"
        assert "expect" in case, f"case {case['id']} 缺少 expect"
        ids = [c["id"] for c in _load_cases()]
        assert ids.count(case["id"]) == 1, f"case id 重复: {case['id']}"


async def test_golden_set_all_pass():
    """跑完整 golden set，任何一条不过都算失败。"""
    runner = _load_runner()
    failures = []
    for case in _load_cases():
        result = await runner.run_case(case)
        if not result["ok"]:
            failures.append(f"{result['id']}: " + "; ".join(result["failures"]))
    assert not failures, "golden set 未全部通过:\n" + "\n".join(failures)
