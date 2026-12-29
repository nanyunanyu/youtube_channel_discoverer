# youtube_channel_discoverer

独立的 YouTube 频道持续发现、初筛与复核入库工具。**不修改 `youtube_link_saver` 代码或直接写入正式 `links.db`**，仅以只读方式读取 `links.db` 作为种子和黑名单，复用 `youtube_tools/data/cookies.txt` 登录态与本机代理 `http://127.0.0.1:7897`。

## 功能

- **多源导种**：只读导入 `youtube_link_saver/data/links.db`、`source.xlsx`、`search_key_words.md`；支持按多语种关键词矩阵（`zh`/`en`/`ja`/`fr`/`de`）补齐物体交互与非英文种子。
- **观看页推荐扩图**：解析 `ytInitialData` 中的 `lockupViewModel`（兼容旧版 `compactVideoRenderer`）及 1 页 `continuation`，过滤自环推荐与 Shorts，按共现源数量与相关性优先队列持续扩展。
- **两层初筛**：
  - Tier-1：标题/简介语种识别（`zh`/`en`/`ja`/`fr`/`de`/`other` + 中英混排提示）+ 正负向关键词打分 + 活跃度/时长筛选。
  - Tier-2：`yt-dlp -J` 抽查频道 1–2 条代表性长视频，验证支持 `≥1080p`（兼容横/竖屏）、`≥24fps` 且含音轨。
- **安全边界**：单线程低频请求（默认 1.5–3.0s 随机间隔），遇 HTTP 429、同意页或人机验证提示立刻熔断暂停，不做任何反爬绕过。
- **复核与同步**：提供 `http://127.0.0.1:8768/` 复核页面与 CSV/JSON 导出；中/英审核通过项与人工排除项可一键同步回 `youtube_link_saver`（`127.0.0.1:8767`），其他语种保留在 `discovery.db` 与导出文件中。

## 常用命令

```sh
# 一键挖首批 100 个达标候选频道（写入 youtube_channel_discoverer/data/discovery.db）
python3 -m youtube_channel_discoverer run-batch --target 100

# 启动本地复核页面（默认 http://127.0.0.1:8768/）
python3 -m youtube_channel_discoverer review

# 查看统计
python3 -m youtube_channel_discoverer stats

# 导出达标候选 CSV
python3 -m youtube_channel_discoverer export --format csv --spec-status pass --output discovered_channels.csv

# 将在复核页批准（zh/en）或人工排除的频道同步到 8767
python3 -m youtube_channel_discoverer sync
```

## 测试

```sh
python3 -m pytest -q youtube_channel_discoverer/tests
```
