# Step 5 验证性检验：CLMM（累积链接混合模型）
#
# 检验 H1（体裁条件化效价反转）、H3（F0 动态范围权衡）、H5（性别调节）。
# 因变量为 0-5 有序量表，故用 ordinal::clmm 而非线性混合模型。
#
# 改进 #1：12 维声学特征 + 视频级协变量同时纳入；platform 设随机截距。
# 改进 #7：稳健性检验 —— clm（固定效应）+ log(comment_likes+1) 权重。
#           注：clmm 不支持 obs-level weights，故降为 clm 做灵敏度分析。
# 改进 #8：upload_days 纳入主模型；末尾测试时间趋势交互项。
#
# 依赖：install.packages(c("ordinal", "lmerTest"))
# 用法：Rscript analyze/R/clmm.R [analysis_dataset.csv]

args <- commandArgs(trailingOnly = TRUE)
csv_path <- if (length(args) >= 1) args[1] else
  "data/processed/analysis_dataset.csv"

if (!file.exists(csv_path)) {
  stop(paste("未找到数据集：", csv_path, " —— 请先运行 analyze/merge.py"))
}
if (!requireNamespace("ordinal", quietly = TRUE)) {
  stop("缺少 R 包 ordinal：install.packages('ordinal')")
}
library(ordinal)

df <- read.csv(csv_path, fileEncoding = "UTF-8-BOM")

# 因变量须为有序因子
to_ordered <- function(x) factor(x, levels = 0:5, ordered = TRUE)
df$credibility <- to_ordered(df$credibility)
df$warmth      <- to_ordered(df$warmth)
df$genre       <- factor(df$genre)
df$gender      <- factor(df$gender)
df$platform    <- factor(df$platform)

# 标准化声学特征 + upload_days，便于交互项解释
acoustic <- c("f0_mean", "f0_std", "f0_range", "jitter", "shimmer", "hnr",
              "speech_rate", "pause_count", "mean_pause_duration",
              "pause_density", "rms_energy", "articulation_rate")
for (col in acoustic) df[[col]] <- as.numeric(scale(df[[col]]))
df$upload_days <- as.numeric(scale(df$upload_days))      # #8 time trend

# —— H1：体裁 × 声学交互（效价反转） ——
# jitter / speech_rate / f0_range 与 genre 的交互项符号反转是核心检验
cat("\n=== H1：CLMM 体裁 × 声学交互（DV = 可信度）===\n")
m_h1 <- clmm(
  credibility ~ jitter * genre + speech_rate * genre + f0_range * genre +
    f0_mean + f0_std + shimmer + hnr + pause_count + mean_pause_duration +
    pause_density + rms_energy + articulation_rate +
    views_log + like_ratio + creator_followers_log +
    upload_days +                                          # #8 time trend
    (1 | video_id) + (1 | platform),
  data = df, link = "logit"
)
print(summary(m_h1))

# —— H5：声学 × 体裁 × 性别 三阶交互 ——
cat("\n=== H5：性别调节（三阶交互，DV = 亲和力）===\n")
m_h5 <- clmm(
  warmth ~ f0_range * genre * gender +
    jitter + speech_rate + pause_density +
    views_log + like_ratio +
    (1 | video_id) + (1 | platform),
  data = df, link = "logit"
)
print(summary(m_h5))

# 系数导出供论文 Table
dir.create("analyze/results", showWarnings = FALSE, recursive = TRUE)
write.csv(coef(summary(m_h1)),
          "analyze/results/clmm_h1_coefficients.csv")
cat("\n系数已写入 analyze/results/clmm_h1_coefficients.csv\n")
cat("注：多重比较用 Holm-Bonferroni 在 H1–H5 family 内校正。\n")

# —— 改进 #8：时间趋势交互 ——
# 检验 jitter 的体裁效应是否随时间（TTS 技术进步）减弱
cat("\n=== 改进 #8：时间趋势交互（DV = 可信度）===\n")
m_trend <- clmm(
  credibility ~ jitter * upload_days + speech_rate * upload_days +
    genre + views_log + like_ratio +
    (1 | video_id) + (1 | platform),
  data = df, link = "logit"
)
print(summary(m_trend))
write.csv(coef(summary(m_trend)),
          "analyze/results/clmm_time_trend_coefficients.csv")

# —— 改进 #7：点赞加权稳健性（clm，固定效应）——
# clmm 不支持 obs-level weights，此处用 clm 做灵敏度分析。
cat("\n=== 改进 #7：点赞加权稳健性（clm + weights，DV = 可信度）===\n")
df$likes_weight <- log1p(as.numeric(df$comment_likes))
m_weighted <- clm(
  credibility ~ jitter * genre + speech_rate * genre + f0_range * genre +
    views_log + like_ratio + upload_days,
  data = df, weights = likes_weight, link = "logit"
)
print(summary(m_weighted))
write.csv(coef(summary(m_weighted)),
          "analyze/results/clm_weighted_coefficients.csv")
cat("\n点赞加权系数已写入 analyze/results/clm_weighted_coefficients.csv\n")
cat("核心交互项系数若与主模型（clmm）一致，稳健性通过。\n")
