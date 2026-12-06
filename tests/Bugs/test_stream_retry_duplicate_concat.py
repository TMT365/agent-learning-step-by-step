"""
用来模拟在流式响应失败下，旧数据的残留
"""
import pytest


def test_stream_retry_clears_old_content():
    """测试：流式响应中断重试时，不会发生内容重复拼接"""

    # 模拟大模型返回的 chunks
    mock_chunks = ["A", "B", "C", "D", "E"]

    # 模拟网络不稳定的 LLM 客户端
    class FlakyLLM:
        def __init__(self):
            self.attempt = 0

        def think_stream(self):
            self.attempt += 1
            if self.attempt == 1:
                # 第一次请求：正常吐出前两个，然后网络断了
                yield "A"
                yield "B"
                raise ConnectionError("Network dropped!")
            else:
                # 第二次请求（重试）：成功吐出所有内容
                for chunk in mock_chunks:
                    yield chunk

    llm = FlakyLLM()

    # 这里模拟你的业务代码（类似 _run_llm_turn 的逻辑）
    collected_content = []
    max_retries = 3

    for i in range(max_retries):
        try:
            # ⚠️ 关键修复点：每次重试前，必须清空旧数据！
            collected_content = []

            for piece in llm.think_stream():
                collected_content.append(piece)
            break  # 如果成功，跳出重试循环
        except ConnectionError:
            if i == max_retries - 1:
                raise  # 重试次数用尽，抛出异常

    # 🔍 断言阶段
    # 因为加了 collected_content = []，所以最终结果应该是干净的 ABCDE
    assert collected_content == ["A", "B", "C", "D", "E"]

    # ❌ 如果你没写 collected_content = []，这里的结果会变成：
    # ["A", "B", "A", "B", "C", "D", "E"] -> 正是你要修复的 duplicate concat bug
