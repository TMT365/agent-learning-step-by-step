"""
记忆模块的回归测试：短记忆的截断与 clear()、长记忆的路径拼接与存取。
每个 test 对应一个真实 bug，测试名后面标注了 bug 现象。
"""
import os

from src.memory import ShortTermMemory, LongTermMemory


# --------------------------------------------------------------------------
# 短记忆（ShortTermMemory）
# --------------------------------------------------------------------------

def test_add_message_keeps_context_as_list_of_dicts():
    """context 必须一直是 list[dict]，否则 OpenAI SDK 收不了。"""
    stm = ShortTermMemory({"role": "system", "content": "SYS"}, capacity=4096)
    stm.add_message({"role": "user", "content": "你好"})
    stm.add_message({"role": "assistant", "content": "你好呀"})

    assert isinstance(stm.context, list)
    assert all(isinstance(m, dict) for m in stm.context)
    assert stm.context[0]["role"] == "system"
    assert stm.context[0]["content"] == "SYS"


def test_truncate_keeps_messages_as_dicts_and_system_first():
    """BUG: _truncate_history 里 list(self.context[0]) 把 dict 拆成了 ['role','content']。"""
    stm = ShortTermMemory({"role": "system", "content": "SYS"}, capacity=100)
    for i in range(12):
        stm.add_message({"role": "user", "content": f"m{i}" + "x" * 40})

    assert isinstance(stm.context, list)
    assert all(isinstance(m, dict) and "role" in m and "content" in m for m in stm.context)
    assert stm.context[0]["role"] == "system"


def test_truncate_reduces_capacity_below_threshold():
    """BUG: 截断后占用率仍然 >80%，导致之后每条消息都触发全量重算（O(n^2)）。"""
    stm = ShortTermMemory({"role": "system", "content": "SYS"}, capacity=100)
    for i in range(12):
        stm.add_message({"role": "user", "content": f"m{i}" + "x" * 40})

    assert stm._current_capacity <= stm._max_capacity * 0.8
    assert stm._current_capacity == stm._calculate_tokens()


def test_truncate_keeps_the_newest_messages():
    """截断应该丢最老的，不是丢最新的。"""
    stm = ShortTermMemory({"role": "system", "content": "SYS"}, capacity=100)
    for i in range(12):
        stm.add_message({"role": "user", "content": f"msg-{i}" + "x" * 40})

    contents = [m["content"] for m in stm.context]
    assert contents[-1].startswith("msg-11")
    assert not any(c.startswith("msg-0") for c in contents)


def test_clear_keeps_context_a_list():
    """BUG: clear() 写成 self.context = self.context[0]，context 变成 dict，
    之后 add_message 直接 AttributeError: 'dict' object has no attribute 'append'。"""
    stm = ShortTermMemory({"role": "system", "content": "SYS"}, capacity=4096)
    stm.add_message({"role": "user", "content": "你好"})

    stm.clear()

    assert isinstance(stm.context, list)
    assert len(stm.context) == 1
    assert stm.context[0]["role"] == "system"
    # clear 之后还能继续用
    stm.add_message({"role": "user", "content": "还能继续用"})
    assert len(stm.context) == 2


def test_clear_resets_current_capacity():
    """BUG: clear() 之后 _current_capacity 仍是旧值。"""
    stm = ShortTermMemory({"role": "system", "content": "SYS"}, capacity=4096)
    stm.add_message({"role": "user", "content": "hello world"})

    stm.clear()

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

    path = LongTermMemory._join_file_path(str(tmp_path), "memory", "memory.json")

    assert path != ""
    assert os.path.isdir(tmp_path / "memory")


def test_save_and_load_roundtrip(tmp_path):
    ltm = LongTermMemory({"role": "system", "content": "SYS"}, 4096, str(tmp_path), "memory")
    ltm.append_history([
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好呀"},
    ])
    ltm.save_memory()

    ltm2 = LongTermMemory({"role": "system", "content": "SYS"}, 4096, str(tmp_path), "memory")
    assert ltm2.load_memory() is True
    assert ltm2.get_history() == [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好呀"},
    ]


def test_load_memory_missing_file_returns_false(tmp_path):
    """BUG: 文件不存在时直接抛 FileNotFoundError，Agent 启动就会崩。"""
    ltm = LongTermMemory({"role": "system", "content": "SYS"}, 4096, str(tmp_path), "memory")
    assert ltm.load_memory() is False


def test_load_memory_corrupted_file_returns_false(tmp_path):
    """文件损坏时不应该让整个程序挂掉。"""
    ltm = LongTermMemory({"role": "system", "content": "SYS"}, 4096, str(tmp_path), "memory")
    os.makedirs(os.path.dirname(ltm.file_path), exist_ok=True)
    with open(ltm.file_path, "w", encoding="utf-8") as f:
        f.write("{ 这不是合法 JSON ")

    assert ltm.load_memory() is False


def test_append_history_respects_capacity(tmp_path):
    ltm = LongTermMemory({"role": "system", "content": "SYS"}, 200, str(tmp_path), "memory")
    for i in range(20):
        ltm.append_history([{"role": "user", "content": f"m{i}" + "x" * 40}])

    assert ltm._current_capacity <= ltm._max_capacity * 0.8
    assert ltm.get_history()[-1]["content"].startswith("m19")
    # 丢的应该是最老的那几条
    assert not any(m["content"].startswith("m0") for m in ltm.get_history())


def test_clear_removes_file(tmp_path):
    ltm = LongTermMemory({"role": "system", "content": "SYS"}, 4096, str(tmp_path), "memory")
    ltm.append_history([{"role": "user", "content": "你好"}])
    ltm.save_memory()
    assert os.path.exists(ltm.file_path)

    ltm.clear()

    assert not os.path.exists(ltm.file_path)
