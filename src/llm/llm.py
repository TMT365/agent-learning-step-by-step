import os,re,time
from dotenv import load_dotenv

load_dotenv()
# from pydantic import SecretStr # 或者 from langchain_core.pydantic_v1 import SecretStr
from openai import OpenAI
from openai import APIConnectionError, APITimeoutError, RateLimitError
from openai.types.chat import ChatCompletionMessageParam
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from typing import Callable, Generator, Iterable, Iterator,Any
from openai import Stream
from src.core.events import EventType
from src.function_call.tool import tool_manager

MODEL_ID = os.environ.get("MODEL_ID")
API_KEY = os.environ.get("API_KEY")
BASE_URL = os.environ.get("BASE_URL")

think_pattern = re.compile(r"<think>(.*?)</think>")

class LLM:
    def __init__(self,model : str = "", api_key : str = "", base_url : str = "", timeout : int = 60, max_retries=3,
            event_sink: Callable[[Any], None] | None = None):
        self.model = model or MODEL_ID
        self.api_key = api_key or API_KEY
        self.base_url = base_url or BASE_URL
        self.timeout = timeout
        # 网络抖动 / 限流这类"可重试"的错误，重试几次
        self.max_retries = max_retries

        # UI 事件出口（可选）。不传就是 None —— LLM 层保持可独立使用。
        self._event_sink = event_sink

        # 传输层收集到的内容：思考过程
        self.thinking_content = ""
        self.final_content = ""

        # 收集函数调用
        self.tools_call : list[dict[str,Any]] = []

        # all() is a built_in Python function. It checks whether all elements in the list are "truthy"
        if not all([self.model, self.api_key, self.base_url]):
            raise ValueError("模型ID、API密钥和服务地址必须被提供或在.env文件中定义。")

        # initialize the openai client, client 只负责搭建信息传输通道————“修路”，并不负责具体的那个模型对话
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)

    def _notify(self, event_type: EventType, text: str = "", **meta) -> None:
        """发一条 UI 事件（没有 sink 时静默）。"""
        if self._event_sink is None:
            return
        from src.core.events import AgentEvent
        self._event_sink(AgentEvent(type=event_type, text=text, meta=meta))


    def think(self, chat_history: list[ChatCompletionMessageParam], temperature: float = 0,
            tools_call_option: bool = False) -> str:

        pieces: list[str] = []

        def _on_retry() -> None:
            # 重试意味着上一次尝试的内容作废 —— 必须清掉，
            # 否则两次尝试的内容会被拼在一起（重复内容）。
            pieces.clear()

        for piece in self.think_stream(chat_history, temperature, tools_call_option, on_retry=_on_retry):
            pieces.append(piece)

        return "".join(pieces).strip()

    def think_stream(self, chat_history: list[ChatCompletionMessageParam], temperature: float = 0,
            tools_call_option: bool = False,
            on_retry: Callable[[], None] | None = None) -> Iterator[str]:
        """流式产出模型内容。

        :param on_retry: 可重试的错误发生、即将重试时调用一次。
            调用方（agent 层）用它把**上一次尝试已经吐出去的内容作废**：
            清空自己收集的分片、通知 UI 丢弃对应的活动块。
            不传就是 None —— LLM 层不关心调用方怎么收拾残局。
        """

        self._notify(EventType.STATUS, f"正在调用 {self.model} 模型...", model=self.model)

        attempt = 0
        while True:

            self.thinking_content = ""
            self.final_content = ""
            self.tools_call = []

            try:
                response : Stream = self.client.chat.completions.create(
                    model=self.model, messages=chat_history,
                    temperature=temperature,
                    tools=tool_manager.openai_tools if tools_call_option else None,
                    stream=True,
                )

                for piece in self._stream_with_think_filter(response):
                    yield piece

                return ""

            except (APIConnectionError, APITimeoutError, RateLimitError) as e:
                # 网络抖动、限流、超时：重试是有意义的，退避一下再来
                attempt += 1
                if attempt > self.max_retries:
                    self._notify(EventType.ERROR, f"调用LLM API失败(已重试 {self.max_retries} 次): {e}")
                    return ""
                # 如果要重试，必须要清空原来留下的内容。否则会有BUG
                #
                # 「清空」这件事只能由调用方做（它才知道自己把分片攒到了哪里、
                # UI 那边哪个 stream_id 要丢），所以通过 on_retry 回调通知它。
                if on_retry is not None:
                    on_retry()
                self._notify(EventType.NOTICE, f"调用LLM API出错({type(e).__name__})，{1.5 * attempt:.1f}s 后重试...")
                time.sleep(1.5 * attempt)
            except Exception as e:
                # 其它错误（鉴权失败、参数不合法等）重试也没用，直接放弃
                self._notify(EventType.ERROR, f"调用LLM API时发生错误: {e}")
                return ""


    def _stream_with_think_filter(self, response: Iterable) -> Generator[str, None, None]:

        is_thinking = False
        buffer = ""  # 缓冲区，用于处理跨 chunk 的标签
        thinking_content = ""  # 收集思考过程（如果需要的话）
        final_content = ""  # 收集最终回答（给上层 Agent 用）
        tools_call_buf: dict[int, dict[str, str]] = {}

        for chunk in response:
            if not chunk.choices:
                continue

            # 获取增量文本 (兼容 DeepSeek-R1 的 reasoning_content)
            delta = chunk.choices[0].delta

            # minimax 的 content 里面会出现 <think>标签，\n\n, "", null 不一定是 None
            if delta.tool_calls is not None:
                self._stream_with_func_tools(delta, tools_call_buf)
                continue

            content_chunk = delta.content or ""
            buffer += content_chunk

            # 如果你用 DeepSeek-R1，它的思考过程在 reasoning_content 里
            if hasattr(delta, 'reasoning_content') and delta.reasoning_content:
                # 直接把思考内容存起来，不往外吐（或者你想流式展示思考过程也可以 yield）
                thinking_content += delta.reasoning_content
                continue

            if not content_chunk:
                continue

            while True:
                if not is_thinking:
                    # 说明之前还没有找到 <think> 标签，但是不确保 <think> 标签不会在其它位置, 也有可能 <think> 里面会嵌套
                    start_index = buffer.find("<think>")
                    if start_index != -1:
                        # 说明找到了，把<think>前面的保留，流式输出
                        is_thinking = True
                        normal_text = buffer[:start_index]
                        if normal_text:
                            final_content += normal_text
                            # 保留思考的内容进入 buffer
                            buffer = buffer[start_index + len("<think>"):]
                            yield normal_text  # <-- 确保流式输出
                    else:
                        # 没找到开始标签。
                        # 为了防止标签被卡在 chunk 边界（比如 "<thi" 和 "nk>"），
                        # 我们保留最后 6 个字符在缓冲区（len("<think>") == 7），其余安全吐出。
                        if len(buffer) > 7:
                            safe_text = buffer[:-7]
                            final_content += safe_text
                            yield safe_text
                            buffer = buffer[-7:]  # 保留尾部 7 个字符
                        break  # 退出 while，等待下一个 chunk
                else:
                    # 当前在思考中，寻找结束标签 </think>
                    end_idx = buffer.find("</think>")
                    if end_idx != -1:
                        # 找到了结束标签
                        # 1. 把思考内容存起来
                        think_text = buffer[:end_idx]
                        thinking_content += think_text

                        # 2. 切换回“正常回答”状态，截断缓冲区
                        is_thinking = False
                        buffer = buffer[end_idx + len("</think>"):]
                        # 注意：这里不要 break，继续循环，因为标签后面可能紧跟着正常的回答文本
                    else:
                        # 没找到结束标签。
                        # 同样为了处理跨 chunk 的 "</thi" 和 "nk>"，保留尾部。
                        if len(buffer) > 8:
                            think_text = buffer[:-8]
                            thinking_content += think_text
                            buffer = buffer[-8:]
                        break  # 退出 while，等待下一个 chunk

        # 流结束，处理缓冲区内最后残留的内容, 这个是把 buffer 里面字符长度小于 7 / 8 的字符输出
        if buffer:
            if is_thinking:  # 说明已经匹配到了 <think>
                thinking_content += buffer
            else:  # 没有匹配到，或是匹配到 </think> 也有可能是出现 <think> 在chunk边界断裂
                final_content += buffer
                yield buffer

        # 上层随时可以拿到"模型的思考过程"和"模型的最终回答"。
        self.thinking_content = thinking_content
        self.final_content = final_content
        self.tools_call = list(tools_call_buf.values())

    @staticmethod
    def _stream_with_func_tools(delta : ChoiceDelta, tools_call_buf : dict[int,dict[str, Any]]) -> None:
        # tool_calls 是列表，不只一个
        tools_call = delta.tool_calls
        if tools_call is None:
            return

        for call in tools_call:
            idx = call.index

            if idx not in tools_call_buf:
                tools_call_buf[idx] = {
                    "id": "",
                    "type" : "function",
                    "function": {
                        "name" : "",
                        "arguments": ""
                    }
                }

            buf = tools_call_buf[idx]

            if call.id:
                buf["id"] = call.id

            if call.type:
                buf["type"] = call.type

            if call.function and call.function.name:
                buf["function"]["name"] = call.function.name

            if call.function and call.function.arguments:
                buf["function"]["arguments"] += call.function.arguments