# Step 5 验证性检验：GAM（广义可加模型）剂量-反应曲线
#
# 检验 H2：停顿密度 → 亲和力的非线性剂量效应。
# 用 mgcv::gam 拟合平滑项 s(pause_density)。
#
# 依赖：install.packages("mgcv")
# 用法：Rscript analyze/R/gam.R [analysis_dataset.csv]

args <- commandArgs(trailingOnly = TRUE)
csv_path <- if (length(args) >= 1) args[1] else
  "data/processed/analysis_dataset.csv"

if (!file.exists(csv_path)) {
  stop(paste("未找到数据集：", csv_path, " —— 请先运行 analyze/merge.py"))
}
if (!requireNamespace("mgcv", quietly = TRUE)) {
  stop("缺少 R 包 mgcv：install.packages('mgcv')")
}
library(mgcv)

df <- read.csv(csv_path, fileEncoding = "UTF-8-BOM")
df$genre <- factor(df$genre)

# —— H2：停顿密度对亲和力的剂量-反应 ——
# 视频级随机效应用 s(video_id, bs="re") 近似
cat("\n=== H2：GAM 停顿密度 → 亲和力 ===\n")
df$video_id <- factor(df$video_id)
# upload_days：时间趋势平滑项（改进 #8）
df$upload_days <- as.numeric(df$upload_days)
m_h2 <- gam(
  warmth ~ s(pause_density, k = 5) + s(mean_pause_duration, k = 5) +
    s(upload_days, k = 4) +                              # #8 time trend
    genre + f0_range + jitter + speech_rate +
    views_log + like_ratio +
    s(video_id, bs = "re"),
  data = df, method = "REML"
)
print(summary(m_h2))

# 剂量-反应曲线
dir.create("analyze/results", showWarnings = FALSE, recursive = TRUE)
png("analyze/results/dose_response_curves.png", width = 1400, height = 400)
par(mfrow = c(1, 3))
plot(m_h2, select = 1, shade = TRUE, main = "H2: 停顿密度 → 亲和力")
plot(m_h2, select = 2, shade = TRUE, main = "停顿时长 → 亲和力")
plot(m_h2, select = 3, shade = TRUE, main = "#8: 时间趋势 → 亲和力")  # #8
dev.off()
cat("\n剂量-反应曲线（含时间趋势）已写入 analyze/results/dose_response_curves.png\n")
