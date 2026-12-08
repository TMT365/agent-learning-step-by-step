"""
回归测试：长期记忆写盘必须「要么写对，要么原样不动」。

⚠️ 背景：
    原来的 save_memory 是往文件末尾**插字符串**（找末尾的 ']'，在前面插逗号+新数据）。
    那套做法有两个真问题：
        1. 队列为空时照样去插 → 写出 ``[...,]`` 这种**尾随逗号**的非法 JSON。
           文件一旦变成非法 JSON，之后每次启动 load_memory 都抛 LoadMemoryError，
           这份历史就再也读不回来了。
        2. 文件已经损坏（末尾不是 ']'）时，插入逻辑什么都不写，
           但代码照样把内存里的队列清空 → **静默丢数据**。

    （说明：正常流程里 _save_to_long_memory 总是「先 append 再 save」，
      所以第 1 条平时碰不到 —— 这正是「我试了很多次没出现」的原因。
      它是健壮性缺口，不是天天都在冒的 bug。）
"""
import json
import os

import pytest

from src.memory import LongTermMemory
from src.memory.errors import SaveMemoryError


QA = [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "在"}]


def test_empty_queue_save_does_not_corrupt_the_file(tmp_path):
    """空队列再存一次，不能把文件写成非法 JSON（原来会写出尾随逗号）。"""
    ltm = LongTermMemory(str(tmp_path), "memory")
    ltm.append_new_qa(QA)
    ltm.save_memory()

    ltm.save_memory()  # 队列已经空了

    with open(ltm.file_path, encoding="utf-8") as f:
        raw = f.read()
    json.loads(raw)  # 必须是合法 JSON（原来这里会直接抛 JSONDecodeError）

    reloaded = LongTermMemory(str(tmp_path), "memory")
    assert reloaded.load_memory() is True
    assert reloaded.get_history() == QA


def test_saving_many_times_keeps_the_file_valid(tmp_path):
    """连续多次保存，文件始终是合法 JSON，历史始终能读回来。"""
    ltm = LongTermMemory(str(tmp_path), "memory")
    for i in range(5):
        ltm.append_new_qa([
            {"role": "user", "content": f"问题{i}"},
            {"role": "assistant", "content": f"回答{i}"},
        ])
        ltm.save_memory()

        with open(ltm.file_path, encoding="utf-8") as f:
            data = json.load(f)
        assert len(data) == 2 * (i + 1)


def test_corrupted_file_is_not_overwritten_and_queue_is_kept(tmp_path):
    """文件坏了 → 明确报错，内存里的数据不丢，磁盘上的原文件也不被覆盖。"""
    ltm = LongTermMemory(str(tmp_path), "memory")
    os.makedirs(os.path.dirname(ltm.file_path), exist_ok=True)
    broken = "{ 这不是合法 JSON "
    with open(ltm.file_path, "w", encoding="utf-8") as f:
        f.write(broken)

    ltm.append_new_qa(QA)
    with pytest.raises(SaveMemoryError):
        ltm.save_memory()

    # 队列还在（数据没丢，只是没落盘）
    assert ltm.get_qa_memory() == QA
    # 原文件也没被覆盖
    with open(ltm.file_path, encoding="utf-8") as f:
        assert f.read() == broken


def test_save_appends_to_existing_history(tmp_path):
    """两轮问答落盘后，读回来应该是 4 条消息（原来的追加逻辑要保留）。"""
    ltm = LongTermMemory(str(tmp_path), "memory")
    ltm.append_new_qa(QA)
    ltm.save_memory()
    ltm.append_new_qa([
        {"role": "user", "content": "再见"},
        {"role": "assistant", "content": "拜拜"},
    ])
    ltm.save_memory()

    reloaded = LongTermMemory(str(tmp_path), "memory")
    assert reloaded.load_memory() is True
    assert len(reloaded.get_history()) == 4


def test_oldest_qa_is_dropped_when_over_capacity(tmp_path, monkeypatch):
    """超过容量预算时丢最老的一问一答（append_new_qa 的 docstring 一直这么承诺）。"""
    monkeypatch.setattr(LongTermMemory, "_MAX_CAPACITY_BYTE", 200)
    ltm = LongTermMemory(str(tmp_path), "memory")

    for i in range(20):
        ltm.append_new_qa([
            {"role": "user", "content": f"问题{i}"},
            {"role": "assistant", "content": f"回答{i}"},
        ])

    assert len(ltm.get_qa_memory()) < 20
    # 丢的是最老的，保住的是最新的
    assert ltm.get_qa_memory()[-1]["content"] == "回答19"
