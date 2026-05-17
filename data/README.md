# 数据字典

> `data/raw/` 与 `data/processed/` 的内容由管线生成，已被 `.gitignore` 忽略，
> 不入库。本文件描述各文件的结构，供复现时核对。

## data/raw/ — 爬取原始数据

```
data/raw/
├── bilibili/
│   ├── videos.json      # 视频元数据列表
│   ├── comments/        # {video_id}.json，每段视频的 Top 100 评论
│   └── audio/           # {video_id}.wav
└── youtube/             # 结构同上
```

### videos.json（每元素一段视频）

| 字段 | 类型 | 说明 |
|------|------|------|
| `video_id` | str | 唯一标识（Bilibili 为 bvid，YouTube 为 video id） |
| `title` | str | 标题（体裁分类输入） |
| `description` | str | 简介（体裁分类输入） |
| `views` | int | 播放量（控制变量；改进 #3 生存偏差分层依据） |
| `likes` | int | 点赞数 |
| `like_ratio` | float | likes / views（在 merge.py 计算） |
| `upload_date` | str | 发布日期 |
| `creator_id` | str | 创作者 ID |
| `creator_followers` | int | 创作者粉丝数（控制变量） |
| `duration` | int | 时长（秒） |
| `tags` | list[str] | 前 3 个标签（辅助体裁分类） |
| `platform` | str | `bilibili` / `youtube` |
| `audio_path` | str | wav 文件路径 |

### comments/{video_id}.json（每元素一条评论）

| 字段 | 类型 | 说明 |
|------|------|------|
| `comment_id` | str | 评论唯一标识 |
| `text` | str | 评论正文 |
| `likes` | int | 评论点赞数 |
| `replies` | int | 回复数 |
| `timestamp` | int | 发布时间戳 |
| `user_level` | int | 用户等级 |

## data/processed/ — 管线产物

| 文件 | 生成者 | 说明 |
|------|--------|------|
| `acoustic_features.csv` | extract/acoustics.py | 12 维声学特征 + video_id + duration_sec |
| `genre_labels.csv` | classify/genre_classifier.py | video_id, genre |
| `gender_labels.csv` | classify/gender_classifier.py | video_id, gender, gender_source |
| `voice_comments.json` | classify/comment_filter.py | LLM 过滤后的语音评价评论 |
| `coded_reception.csv` | code/reception_coder.py | 评论级 6 维感知评分 |
| `coded_reception_double.csv` | code/reception_coder.py | 15% 双重编码（信度用） |
| `coding_probes.json` | code/reception_coder.py | 操纵检验探针结果 |
| `analysis_dataset.csv` | analyze/merge.py | 最终评论级分析数据集（1,500–3,000 行） |
| `analysis_dataset_with_mismatch.csv` | analyze/mismatch_index.py | 增列 mismatch_index |

### analysis_dataset.csv 列

- **因变量（6）**：credibility, professionalism, warmth, ai_ness, eeriness, engagement（各 0–5）
- **声学自变量（12）**：f0_mean, f0_std, f0_range, jitter, shimmer, hnr, speech_rate, pause_count, mean_pause_duration, pause_density, rms_energy, articulation_rate
- **调节变量**：genre（4 类），gender（男/女/不明确）
- **控制变量**：platform, views, views_log, like_ratio, creator_followers_log, upload_date
- **键**：comment_id, video_id
