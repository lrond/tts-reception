# OSF 预注册 — Mandarin TTS Prosodic Reception

> 决策 4：任何视频爬取**之前**提交至 osf.io，禁运 12 个月。
> 占位项以 `[待填]` 标出，须在爬取前补齐。

```
Title: Genre-Conditioned Acoustic-Reception Associations in Mandarin
       AI-Dubbed Video Content: A Computational Content Analysis

Authors: [Your name], [Supervisor name]
Date: [Pre-scraping date]

1. STUDY INFORMATION
1.1 Hypotheses（使用关联性语言，见决策 3）:
    H1 体裁条件化效价反转：低 jitter + 快语速 + 窄 F0 的声学配置，
       在新闻体裁中与较高可信度相关联，在叙事体裁中与较低亲和力、
       较高 AI 感相关联。交互项符号反转为核心检验。
    H2 停顿—亲和力剂量效应：较高的微停顿密度与较高的亲和力评分
       相关联，且关系为非线性。
    H3 F0 动态范围权衡：较宽 F0 范围与叙事体裁中较高亲和力相关联，
       与新闻体裁中较低专业度相关联。
    H4 韵律不一致恐怖谷：mismatch index 越高，eeriness 评分越高。
    H5 性别调节：H1 的效价反转强度因语音性别而异。

2. DESIGN PLAN
2.1 Study type: Observational computational content analysis.
2.2 Blinding: Hand-labeling of validation samples conducted blinded
    to LLM output.
2.3 Study design: Cross-sectional content analysis with video-level
    acoustic features as IVs, comment-level coded reception as DVs,
    genre and voice gender as moderators.

3. SAMPLING PLAN
3.1 Target: 280 videos (scalable to 360 contingent on power
    simulation), minimum 45 per genre × gender cell.
3.2 Source: Bilibili (200) + YouTube Mandarin (80).
3.3 Search keywords: 见 scrape/config.yaml（14 个 Bilibili + 8 个
    YouTube 关键词，逐字锁定）。
3.4 Inclusion: Mandarin AI-dubbed, audio 10–120s, public comments,
    posted within 24 months.
3.5 Exclusion: Music-dominant; multi-speaker overlap; detected human
    voice; high music-to-speech ratio.

4. VARIABLES
4.1 IVs (video-level): F0 mean, F0 std, F0 range, jitter, shimmer,
    HNR, speech rate, pause count, mean pause duration, pause density,
    RMS energy, articulation rate.
4.2 Moderators: Genre (4-level), voice gender (3-level).
4.3 Controls: views (log), like_ratio, creator_followers (log),
    upload_date, platform.
4.4 DVs (comment-level): Credibility, professionalism, warmth,
    AI-ness, eeriness, engagement (each 0–5 ordinal).
4.5 Derived: Mismatch index = |z(1-jitter) - z(1-CV(pauses))|.

5. ANALYSIS PLAN
5.1 Confirmatory (Holm-corrected within H1–H5):
    H1: CLMM with genre × acoustic-profile interaction
    H2: GAM dose-response for pause density on warmth
    H3: CLMM with genre × F0_range interaction
    H4: LRT adding mismatch index to baseline
    H5: Three-way interaction profile × genre × gender
5.2 Exploratory: SHAP; PDP; platform stratification.
5.3 Multiplicity: Holm-Bonferroni within H1–H5 family.

6. DECISION RULES
6.1 Genre classifier failure → 2-pass consensus → dimensional rubric
    → collapse to 2×2 (Decision 1)。验证门槛：总体准确率 ≥ 0.80、
    无单类 < 0.70、κ ≥ 0.75。
6.2 Power failure → scale to 360 → collapse to 2×2 (Decision 2)。
6.3 Dimension ICC < 0.5 → downgrade to exploratory.
6.4 Acoustic extraction failure > 10% → switch to to_pitch_cc()
    （extract/acoustics.py 的 PITCH_METHOD = 'cc'）。

7. CODE AND DATA
GitHub: [URL, lodged before scraping]
OSF: [URL, embargoed 12 months]

8. POWER ANALYSIS
[paste analyze/power_simulation.py 的输出：脚本、参数、功效估计值]

9. ETHICS
No human subjects. Public data. Platform ToS respected.
No identifiable user information published.
```

## 锁定的分类器 Prompt

体裁分类与评论过滤 Prompt 逐字存于：
- `classify/prompts/genre.txt`
- `classify/prompts/comment_filter.txt`
- `code/prompts/coding.txt`

提交预注册时须将三份 Prompt 全文附入附录。
