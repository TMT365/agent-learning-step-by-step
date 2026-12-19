"""
记忆模块的回归测试：短记忆的截断与 clear()、长记忆的路径拼接与存取。
每个 test 对应一个真实 bug，测试名后面标注了 bug 现象。
"""
import os
import pytest

from src.memory import Memory, LongTermMemory, LoadMemoryError


# --------------------------------------------------------------------------
# 短记忆（Memory）
# --------------------------------------------------------------------------

def test_add_message_keeps_context_as_list_of_dicts():
    """
    原来的维护属性 context:list[dict]，现在变成 _context_dict: dict[int,dict]。
    可通过 .context 获取同样的 list[dict] / list[ChatCompletionMessageParam]
    """

    stm = Memory({"role": "system", "content": "SYS"}, capacity=4096)
    stm.add_message({"role": "user", "content": "你好"},1)
    stm.add_message({"role": "assistant", "content": "你好呀"},1)

    assert isinstance(stm.context, list)
    assert all(isinstance(m, dict) for m in stm.context)
    assert stm.context[0]["role"] == "system"
    assert stm.context[0]["content"] == "SYS"


def test_truncate_keeps_messages_as_dicts_and_system_first():
    """BUG: _truncate_history 里 list(self.context[0]) 把 dict 拆成了 ['role','content']。"""
    stm = Memory({"role": "system", "content": "SYS"}, capacity=100)
    for i in range(12):
        stm.add_message({"role": "user", "content": f"m{i}" + "x" * 40}, i+1)

    assert isinstance(stm.context, list)
    assert all(isinstance(m, dict) and "role" in m and "content" in m for m in stm.context)
    assert stm.context[0]["role"] == "system"


def test_truncate_reduces_capacity_below_threshold():
    """BUG: 截断后占用率仍然 >80%，导致之后每条消息都触发全量重算（O(n^2)）。"""
    stm = Memory({"role": "system", "content": "SYS"}, capacity=100)
    for i in range(12):
        stm.add_message({"role": "user", "content": f"m{i}" + "x" * 40},i+1)

    assert stm._current_capacity <= stm._threshold
    assert stm._current_capacity == stm._calculate_tokens()


def test_truncate_keeps_the_newest_messages():
    """截断应该丢最老的，不是丢最新的。"""
    stm = Memory({"role": "system", "content": "SYS"}, capacity=100)
    for i in range(12):
        stm.add_message({"role": "user", "content": f"msg-{i}" + "x" * 40},i+1)

    contents = [m["content"] for m in stm.context]
    assert contents[-1].startswith("msg-11")
    assert not any(c.startswith("msg-0") for c in contents)


def test_clear_keeps_context_a_list():
    """BUG: clear() 写成 self.context = self.context[0]，context 变成 dict，
    之后 add_message 直接 AttributeError: 'dict' object has no attribute 'append'。"""
    stm = Memory({"role": "system", "content": "SYS"}, capacity=4096)
    stm.add_message({"role": "user", "content": "你好"},1)

    stm.clear()

    assert isinstance(stm.context, list)
    assert len(stm.context) == 1
    assert stm.context[0]["role"] == "system"
    # clear 之后还能继续用
    stm.add_message({"role": "user", "content": "还能继续用"},1)
    assert len(stm.context) == 2


def test_clear_resets_current_capacity():
    """BUG: clear() 之后 _current_capacity 仍是旧值。"""
    stm = Memory({"role": "system", "content": "SYS"}, capacity=4096)
    stm.add_message({"role": "user", "content": "hello world"},1)

    stm.clear()

    assert stm._current_capacity == stm._calculate_tokens()


def test_calculate_tokens_handles_none_content():
    """BUG: content 是 None 的消息（只带 tool_calls 的 assistant 消息）
    在算 token 时会走到 encode(None)，直接抛 TypeError。"""
    stm = Memory({"role": "system", "content": "SYS"}, capacity=4096)

    stm.add_message({"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "T", "arguments": "{}"}}]}, 1)

    assert stm._current_capacity == stm._calculate_tokens()


def test_trim_current_turn_when_a_single_turn_is_too_big():
    """旧轮次都丢光了还是超阈值 → 只能从**当前这一轮内部**裁。

    裁剪的规矩：
        1. 用户的提问必须留着；
        2. 只整组丢「assistant + 它后面的 tool 结果」，
           不能留下「有 tool 结果、但没有对应 tool_calls」的残缺序列（那样 API 会报 400）。
    """
    stm = Memory({"role": "system", "content": "SYS"}, capacity=120)
    turn = 1
    stm.add_message({"role": "user", "content": "问题"}, turn)
    for i in range(6):
        stm.add_message({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"call_{i}", "type": "function",
             "function": {"name": "T", "arguments": "{}"}}]}, turn)
        stm.add_message({"role": "tool", "tool_call_id": f"call_{i}", "content": "结果" * 20}, turn)

    messages = stm._context_dict[turn]["message"]
    assert messages[0]["role"] == "user" and messages[0]["content"] == "问题", "用户提问被裁掉了"

    assistant_ids = {
        call["id"]
        for m in messages if m.get("role") == "assistant"
        for call in m.get("tool_calls", [])
    }
    for m in messages:
        if m.get("role") == "tool":
            assert m["tool_call_id"] in assistant_ids, "留下了没有 tool_calls 的孤儿 tool 消息"

    assert stm._current_capacity == stm._calculate_tokens()


# --------------------------------------------------------------------------
# 长记忆（LongTermMemory）
# --------------------------------------------------------------------------

def test_join_file_path_keeps_relative_dir_path():
    """BUG: 相对 dir_path 被丢弃，落点跑到 cwd 之外去了。"""
    path = LongTermMemory._join_file_path("./sub", "memory", "memory.json")
    assert path.endswith(os.path.join("sub", "memory", "memory.json"))
    assert path == os.path.normpath(path)


def test_join_file_path_is_stable_when_dir_already_exists(tmp_path):
    """BUG: 目录已存在时走 else 分支 return ""，save_memory 抛 FileNotFoundError: ''。"""
    (tmp_path / "memory").mkdir()

    path = LongTermMemory._join_file_path(str(tmp_path), "memory", "memory")

    assert path != ""
    assert os.path.isdir(tmp_path / "memory")


def test_save_and_load_roundtrip(tmp_path):
    ltm = LongTermMemory( str(tmp_path), "memory")
    ltm.append_new_qa([
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好呀"},
    ])
    ltm.save_memory()

    ltm2 = LongTermMemory( str(tmp_path), "memory")
    assert ltm2.load_memory() is True
    assert ltm2.get_history() == [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好呀"},
    ]


def test_load_memory_missing_file_raise_LoadMemoryError(tmp_path):
    """BUG: 文件不存在时直接抛 FileNotFoundError，Agent 启动就会崩。"""
    ltm = LongTermMemory(str(tmp_path), "memory")
    with pytest.raises(LoadMemoryError) :
        ltm.load_memory()


def test_load_memory_corrupted_file_raises_LoadMemoryError(tmp_path):
    """文件损坏时不应该让整个程序挂掉（Agent 会捕获 AgentMemoryError 并提示用户）。"""
    ltm = LongTermMemory(str(tmp_path), "memory")
    os.makedirs(os.path.dirname(ltm.file_path), exist_ok=True)
    with open(ltm.file_path, "w", encoding="utf-8") as f:
        f.write("{ 这不是合法 JSON ")

    with pytest.raises(LoadMemoryError):
        ltm.load_memory()



def test_clear_removes_file(tmp_path):
    ltm = LongTermMemory(str(tmp_path), "memory")
    ltm.append_new_qa([{"role": "user", "content": "你好"}])
    ltm.save_memory()
    assert os.path.exists(ltm.file_path)
    ltm.clear()
    assert not os.path.exists(ltm.file_path)
