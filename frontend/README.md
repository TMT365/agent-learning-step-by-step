# Agent 手记 · ReAct Web

ReAct Agent 的网页端：Vue 3 + TypeScript + Vite，组件使用 Element Plus 按需引入。

## 启动

**生产构建（由 FastAPI 服务托管）：**

```bash
cd frontend
npm install
npm run build
```

构建完成后，在仓库根目录启动后端（使用项目环境的 `uvicorn`）：

```bash
uvicorn src.web.app:app --host 0.0.0.0 --port 8000
```

打开 http://127.0.0.1:8000/ 。后端在启动时挂载已存在的 `frontend/dist`，所以请在构建之后启动（或重启）后端。`npm run build` 会先执行 `vue-tsc -b` 做类型检查。

**前端开发模式：**

```bash
cd frontend
npm run dev
# 打开 http://localhost:5173/
```

Vite 会把同源的 `/api` 请求代理到 `http://127.0.0.1:8000`，因此需要同时运行后端。

## 页面能力

- 新建对话、查看历史列表、切换对话、删除对话（需确认）
- 用户提问后流式展示：思考、行动 / 工具调用（参数、返回、耗时、成功或失败）、最终回答
- 执行过程生成时自动展开，回答完成后自动折叠，可再展开查看每一步；工具卡片可单独折叠
- 回答可复制；输入框支持 Enter 发送、Shift + Enter 换行、输入法组合输入
- 后端离线时显示提示与重试入口；请求失败或重试耗尽时显示“未完成”及可读错误
- 窄屏（≤ 900px）下侧栏变为抽屉，可从顶部菜单打开，点遮罩或按 Esc 关闭

## 说明

- 对话列表保存在当前页面内存中，刷新页面后会清空界面上的列表；后端进程内仍保留未删除的会话记录（占用内存），后端重启也会清空这些记录。
- 前端代码入口：`src/App.vue`（界面）、`src/chat.ts`（事件帧到界面状态的归并）、`src/composables/useAgentChat.ts`（SSE 订阅与会话操作）、`src/api.ts`（HTTP 客户端）。
- 接口与事件协议见仓库的 `src/web/app.py`。
