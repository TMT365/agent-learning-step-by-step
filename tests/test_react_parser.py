"""
ReAct 协议解析器（ReActSteamParser）的回归测试。
"""
from src.agent import ReActSteamParser
from src.function_call.tool import ToolManager


def feed_all(text: str) -> ReActSteamParser:
    parser = ReActSteamParser()
    parser.feed(text)
    parser.close()
    return parser


def test_second_thought_stays_in_thought_state():
    """BUG: thought 状态里遇到第二个 "Thought:" 被当成 "Action:"，
    导致第二段思考被误判成行动（实测得到 ('action', ' second')）。"""
    parser = feed_all("Thought: first\nThought: second\nAction: Search[hello]")

    assert "second" in parser.thought
    assert "second" not in parser.action
    assert parser.action.strip() == "Search[hello]"


def test_action_line_is_captured():
    parser = feed_all("Thought: 我要搜索\nAction: Search[北京天气]\n")

    assert parser.action.strip() == "Search[北京天气]"
    assert parser.saw_finish is False


def test_finish_answer_with_nested_brackets():
    parser = feed_all("Thought: 想好了\nAction: Finish[数组[1,2]]")

    assert parser.saw_finish is True
    assert parser.answer == "数组[1,2]"


def test_finish_answer_is_streamed_in_pieces():
    """答案要能跨 chunk 拼回来。"""
    parser = ReActSteamParser()
    events = []
    for piece in ["Thought: t\nAction: Fin", "ish[北京", "今天晴]"]:
        events.extend(parser.feed(piece))
    events.extend(parser.close())

    assert "".join(t for k, t in events if k == "answer") == "北京今天晴"
    assert parser.answer == "北京今天晴"


def test_direct_answer_produces_no_action():
    """模型直接回答（没有 Action 行）时，action 必须为空。"""
    parser = feed_all("Thought: 我直接回答\n答案是 42。")

    assert parser.action == ""
    assert parser.saw_finish is False


def test_thought_and_action_are_accumulated():
    parser = feed_all("Thought: 我要搜索天气\nAction: Search[天气]\n")

    assert "我要搜索天气" in parser.thought


def test_answer_containing_action_keyword_is_not_mistaken_for_action():
    """答案里出现 "Action:" 字样不应该把答案切碎。"""
    parser = feed_all("Thought: t\nAction: Finish[请输出 Action: 这一行]\n")

    assert parser.saw_finish is True
    assert parser.answer == "请输出 Action: 这一行"
