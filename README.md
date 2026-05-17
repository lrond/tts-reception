# Mandarin TTS Prosodic Reception — 研究代码库

对 280–360 段 Bilibili + YouTube 普通话 AI 配音视频做计算内容分析：
parselmouth 提取 12 维声学特征，LLM 编码真实评论的 6 维感知评分，
用 Random Forest + SHAP + CLMM 建模声学→感知映射。
研究设计详见 `TTS Research Plan (Complete)_副本.md`。

## 环境准备

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # 填入 MiMo / Bilibili 凭证
```

R 依赖（CLMM / GAM 验证性检验）：

```r
install.packages(c("ordinal", "mgcv", "lmerTest"))
```

外部工具：`yt-dlp`（YouTube/Bilibili 音频下载）须在 PATH 中。

## 凭证

复制 `.env.example` 为 `.env` 并填写：

- `MIMO_API_KEY` — 小米 MiMo LLM，分类与编码（端点 token-plan-cn.xiaomimimo.com）
- `BILIBILI_SESSDATA` / `BILIBILI_BILI_JCT` / `BILIBILI_BUVID3` —
  浏览器登录 Bilibili 后从 Cookie 复制（抓评论需登录态）

未填凭证时，需要凭证的脚本会打印提示并安全退出，不会崩溃。

## 管线运行顺序

```
Pre-flight  python analyze/power_simulation.py            # 决策 2 功效模拟（无需凭证）
            python extract/quality_check.py --batch <dir> # 决策 5 试提取
            python classify/genre_classifier.py --validate gold.csv  # 决策 1

Step 1  python scrape/bilibili_scraper.py [--limit N]
        python scrape/youtube_scraper.py  [--limit N]
        python scrape/comment_collector.py            # Bilibili 评论 + 音频
Step 2  python extract/acoustics.py --batch data/raw/bilibili/audio
Step 3  python classify/genre_classifier.py
        python classify/gender_classifier.py
        python classify/comment_filter.py [--audit 30]
Step 4  python code/reception_coder.py --double 0.15
        python code/reliability.py                    # ICC 信度
Step 5  python analyze/merge.py
        python analyze/mismatch_index.py
        Rscript analyze/R/clmm.R
        Rscript analyze/R/gam.R
        python analyze/shap_analysis.py [--stratify]
Step 6  python analyze/visualizations/plots.py
```

所有 Python 脚本均含 `--help`。脚本顶部已注入仓库根到 `sys.path`，
可直接 `python <path>` 运行，无需 `python -m`。

## 目录结构

```
common/    LLM 客户端、IO 工具
scrape/    Step 1 爬取（config.yaml 含关键词与限速）
extract/   Step 2 声学提取 + 音乐检测 + 质量检查
classify/  Step 3 体裁/性别分类 + 评论过滤（prompts/ 锁定 Prompt）
code/      Step 4 6 维编码 + 信度（prompts/ 锁定 Prompt）
analyze/   Step 5–6 合并、功效模拟、SHAP、CLMM/GAM、可视化
data/      raw/ + processed/（不入库，见 data/README.md 数据字典）
preregistration/  OSF 预注册
manuscript/       论文章节与图表
```

## 已内建的 Critical 改进（研究计划 💡 节）

- **#1 因果统计控制**：`merge.py` 输出全部 12 声学特征 + 视频级协变量；
  `clmm.R` 设 `platform` 随机截距。
- **#2 编码信度**：`reception_coder.py` 含操纵检验探针 + 15% 双重编码；
  `reliability.py` 算逐维度 ICC。
- **#3 生存偏差对照**：`config.yaml` 配低播放量子样本；
  `shap_analysis.py --stratify` 做分层比较。

🟡/🟢 改进（视觉混杂、wav2vec 嵌入、TTS 引擎识别、点赞加权、时间趋势）
当前仅留 TODO 钩子，未实现。
