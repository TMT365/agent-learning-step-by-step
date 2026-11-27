"""
pytest -s tests/test_stream_response.py
"""
from src.llm import LLM
from src.function_call.tool import tool_manager
from openai import Stream
from openai.types.chat import ChatCompletionChunk
llm = LLM()

def test_stream_response():
    response : Stream = llm.client.chat.completions.create(
        model=llm.model,
        messages=[
            {
                "role": "system",
                "content": "你是一个能力出众的 AI 助手。你可以通过调用提供的工具（Tools）来协助用户解决问题。",
            },
            {
                "role": "user",
                "content": "查询北京和唐山的经纬度,你看好参数的要求",
            }
        ],
        tools=tool_manager.openai_tools,
        stream=True,
    )

    # print(message.model_dump_json(indent=2, ensure_ascii=False))
    tools_call_buf : dict[int,dict[str, str]]= {}

    for message in response:
        # 解析
        delta = message.choices[0].delta
        if not delta:
            continue

        if not delta.tool_calls:
            continue

        llm._stream_with_func_tools(delta, tools_call_buf)

