# Alcohol Study Corpus Clipper — 双人极速版安装与上手指南

专为 **2 人团队** 打造的 Chrome / Edge **Manifest V3 侧边栏一键采集插件**（类似 Notion Web Clipper，纯人工浏览辅助，不绕过验证码、不自动爬取）。

## 1. 一分钟安装（两人各自装在 Chrome 或 Edge 上）
1. 浏览器地址栏输入 `chrome://extensions/`（Edge 输入 `edge://extensions/`）回车；
2. 打开右上角 **「开发者模式 (Developer mode)」**；
3. 点左上角 **「加载已解压的扩展程序 (Load unpacked)」**，选中本文件夹：
   `chrome_clipper_extension`
4. 点击浏览器右上角拼图图标，固定 **Alcohol Study Corpus Clipper**，点一下即可在右侧常驻打开！

## 2. 双人分工与极速流程（支持单条划选 + 一页批量提取！）
- **队员 1（选 `中文组 ZH`）**：目标 **200–250 条**（知乎 ~90 + 小红书 ~90 + 微博/豆瓣/B站 ~70），每组 Q1–Q7 各 29–36 条；
- **队员 2（选 `英文组 EN`）**：目标 **200–250 条**（Reddit `r/teenagers`, `r/AskReddit`, `r/Parenting`, `r/stopdrinking` ~180 + Quora ~70），每组 Q1–Q7 各 29–36 条。

**两种抓取模式，按页面自由选：**
- **模式 A｜多回答/多评论页（知乎问题页、Reddit 帖子页、Quora、豆瓣、小红书评论区）**：
  直接点侧边栏 **「批量提取本页多条回答」** → 插件自动扫描整页，**自动踢掉广告、短评（<30汉字/<25英文词）与已采集重复链接**，自动解析每条回答的独立 `/answer/` 或 `/comments/` 链接和年份、自动脱敏 `@用户名`，并默认勾选前 **5 条**（防止单一问题垄断样本），核对一眼后点 **「一键保存已勾选」**，**一页 5 秒入库 5 条！**
- **模式 B｜单条精准摘录**：
  用鼠标**划选**某条回答或笔记正文，按 **`Alt + Shift + C`**（或右键 →「一键抓取到酒精研究表」），插件自动回溯该回答的独立 URL 与年份，再按 **`⌘ + Enter`（Windows `Ctrl + Enter`）** 秒存。

## 3. 导出与交稿
采完后点右上角 **「导出 CSV」**，队员 1 得到 `member_1_zh.csv`，队员 2 得到 `member_2_en.csv`，两份文件放进 `collection_kit/`（或直接发给研究主管）即可一键质检合并、抽 10% 盲标表并重跑全部 SVD 与 Word 终稿！
