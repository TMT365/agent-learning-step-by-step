import { createApp } from 'vue'

// 只引入全局基础样式与 CSS 变量；组件样式由 unplugin 按需注入。
import 'element-plus/theme-chalk/base.css'
import './style.css'
import App from './App.vue'

createApp(App).mount('#app')
