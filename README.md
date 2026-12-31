# youtube_channel_discoverer

独立的 YouTube 频道持续发现、初筛与复核入库工具。**不修改 `youtube_link_saver` 代码或直接写入正式 `links.db`**，仅以只读方式读取 `links.db` 作为种子和黑名单，复用 `youtube_tools/data/cookies.txt` 登录态与本机代理 `http://127.0.0.1:7897`。

## 功能

- **多源导种**：只读导入 `youtube_link_saver/data/links.db`、`source.xlsx`、`search_key_words.md`；支持按多语种关键词矩阵（`zh`/`en`/`ja`/`fr`/`de`）补齐物体交互与非英文种子。
- **观看页推荐扩图**：解析 `ytInitialData` 中的 `lockupViewModel`（兼容旧版 `compactVideoRenderer`）及 1 页 `continuation`，过滤自环推荐与 Shorts，按共现源数量与相关性优先队列持续扩展。
- **多层初筛与视觉质检**：
  - Tier-1：标题/简介语种识别（`zh`/`en`/`ja`/`fr`/`de`/`other` + 中英混排提示）+ 正负向关键词打分 + 活跃度/时长筛选。
  - Tier-2：`yt-dlp -J` 抽查频道 1–2 条代表性长视频，验证支持 `≥1080p`（兼容横/竖屏）、`≥24fps` 且含音轨。
  - Tier-2.5：`thumb-screen` 匿名并发抓取 `hq1/hq2/hq3.jpg` 3 帧缩略图 + YuNet 前景人数预筛 + 本地 SigLIP/YOLO11n-Pose 语义预筛（静态 AI 插画/非真人 + `object_interaction` 手持物品）。
  - Tier-3：`visual-check` 按 MP4 `sidx` 分片抽样，屏蔽底部 18% 字幕带，检测无切镜 `≥5s` 连续段、RANSAC 背景光流稳定度、仿射补偿人脸帧差（抗 Ken Burns 伪动）、前景人数、分屏/画中画、AI 插画及手持物品交互。
- **类别隔离人脸库与时长配额**：
  - 物理分库隔离 `conversation`（`face_bank_conversation.sqlite3`，前缀 `conv_p_`）与 `object_interaction`（`face_bank_object_interaction.sqlite3`，前缀 `obj_p_`）。
  - 使用 YuNet + Intel 0095（自动委托 `face_dedup/.venv/bin/python`，可选 `sface`）跨视频合并同人，并结合本地躯干服装与去人像背景描述子强制执行「同人同背景同服装 `≤ 15s`、同人不同背景/服装总时长 `≤ 60s`」配额校验与可逆人工复核。
- **安全边界**：单线程低频请求（默认 1.5–3.0s 随机间隔），遇 HTTP 429、同意页或人机验证提示立刻熔断暂停，不做任何反爬绕过。
- **复核与同步**：提供 `http://127.0.0.1:8768/` 复核页面与 CSV/JSON 导出；中/英审核通过项与人工排除项可一键同步回 `youtube_link_saver`（`127.0.0.1:8767`），其他语种保留在 `discovery.db` 与导出文件中。

## 常用命令

```sh
# 一键挖首批 100 个达标候选频道（写入 youtube_channel_discoverer/data/discovery.db）
python3 -m youtube_channel_discoverer run-batch --target 100

# 启动本地视觉快筛与复核台（默认 http://127.0.0.1:8768/，加 --open 自动打开浏览器）
python3 -m youtube_channel_discoverer review --open

# 查看统计
python3 -m youtube_channel_discoverer stats

# 导出达标候选 CSV
python3 -m youtube_channel_discoverer export --format csv --spec-status pass --output discovered_channels.csv

# 将在复核页批准（zh/en）或人工排除的频道同步到 8767
python3 -m youtube_channel_discoverer sync

# 3 帧极速预筛与免整片视觉抽检（默认自动启用本地 AI 插画与手持物品语义检测，可加 --no-semantic 跳过）
python3 -m youtube_channel_discoverer thumb-screen --limit 200
python3 -m youtube_channel_discoverer visual-check --limit 30 --all-enriched --require-thumb-pass

# 对本地视频切片或图片目录单独执行 AI 插画与手持物品判定
python3 -m youtube_channel_discoverer semantic-check /path/to/clip.mp4 --kind object_interaction

# 导入已下载切片 manifest 并扫描入类别隔离人脸库（15s/60s 配额校验）
python3 -m youtube_channel_discoverer import-clips /path/to/manifest.json
python3 -m youtube_channel_discoverer face-scan --batch-name sample_clips_30
python3 -m youtube_channel_discoverer face-stats
python3 -m youtube_channel_discoverer face-review --category conversation --track-id <track_id> --new-person
python3 -m youtube_channel_discoverer face-export
```

## 测试

```sh
python3 -m pytest -q youtube_channel_discoverer/tests
```
