"""
**主题**：所有颜色 / 样式令牌集中在这里。

为什么要集中：
    散落的 "bold cyan" 魔法字符串一旦多了，换主题就得满仓库找。
    所有样式只在这里定义一次，改配色 = 改一个文件，业务代码零改动。

样式名沿用 Rich 的标记语法（bold / dim / italic / 颜色名）。
"""


class Theme:
    """颜色与样式令牌。全部是类属性，直接当字符串用。"""

    # ---- 角色 ----
    USER = "bold cyan"
    """用户输入的提问。"""

    ASSISTANT = "white"
    """助手最终答案的正文。"""

    THOUGHT = "dim italic"
    """思考过程。刻意压暗 —— 它又长又不重要，是给用户「可折叠」的心智负担源。"""

    ACTION = "bold magenta"
    """ReAct 的 Action 行。"""

    TOOL_NAME = "bold yellow"
    """工具名。"""

    TOOL_ARG = "cyan"
    """工具参数摘要。"""

    TOOL_OK = "bold green"
    """工具执行成功标记。"""

    TOOL_FAIL = "bold red"
    """工具执行失败标记。"""

    ERROR = "bold red"
    """错误信息。"""

    NOTICE = "dim yellow"
    """流程提示。"""

    STATUS = "dim white"
    """状态栏瞬时消息。"""

    # ---- 结构 ----
    PANEL_BORDER = "cyan"
    """面板边框。"""

    PANEL_TITLE = "bold cyan"
    """面板标题。"""

    RULE = "dim cyan"
    """分隔线。"""

    LABEL = "bold"
    """字段名前缀（如 "耗时"、"步骤"）。"""


__all__ = ["Theme"]
