"""
Memory 层自定义异常
"""

class AgentMemoryError(Exception):
    """Memory 层基础异常"""
    def __init__(self, message: str, file_path: str = ""):
        # 1. 调用父类 Exception 的初始化，保存基础错误信息
        super().__init__(message)
        # 2. 保存额外上下文
        self._message = message
        self._file_path = file_path

    # 3. 重写 __str__ 方法（可选），决定 print(e) 时打印什么
    def __str__(self):
        return f"{self._message} (path: {self._file_path})"

class PathParameterError(AgentMemoryError):
    """路径参数错误"""
    def __init__(self, message: str, file_path: str = ""):
        super().__init__(message,file_path)

class LoadMemoryError(AgentMemoryError):
    """加载记忆文件失败"""
    def __init__(self, message: str, file_path: str = ""):
        super().__init__(message,file_path)

class SaveMemoryError(AgentMemoryError):
    """保存记忆文件失败"""
    def __init__(self, message: str, file_path: str = ""):
        super().__init__(message,file_path)