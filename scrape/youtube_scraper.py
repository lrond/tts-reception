"""Step 1b：YouTube 普通话视频元数据 + 音频 + 评论爬取。

通过 yt-dlp 命令行完成。yt-dlp 无需 API key，但须本机已安装。
检索用 ytsearch，音频转 wav，评论写 .info.json。

用法：
    python scrape/youtube_scraper.py            # 全量
    python scrape/youtube_scraper.py --limit 20 # 试运行
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.io_utils import DATA_RAW, ROOT, get_logger, load_yaml, write_json

log = get_logger("youtube_scraper")
CONFIG = load_yaml(ROOT / "scrape" / "config.yaml")


def _check_yt_dlp() -> bool:
    """确认 yt-dlp 可用。"""
    if shutil.which("yt-dlp") is None:
        log.error("未找到 yt-dlp。请先安装：pip install yt-dlp")
        return False
    return True


def search_keyword(keyword: str, n: int) -> list[str]:
    """用 yt-dlp 的 ytsearch 检索，返回视频 URL 列表。"""
    cmd = ["yt-dlp", f"ytsearch{n}:{keyword}", "--flat-playlist",
           "--print", "url", "--skip-download"]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    return [u for u in out.stdout.splitlines() if u.strip()]


def fetch_video(url: str, audio_dir: Path, comment_dir: Path) -> dict | None:
    """下载单个视频的音频（wav）+ 评论 + 元数据。"""
    cmd = [
        "yt-dlp", url,
        "--extract-audio", "--audio-format", "wav",
        "--write-comments", "--write-info-json",
        "--paths", f"home:{audio_dir}",
        "--output", "%(id)s.%(ext)s",
        "--no-playlist",
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=True)
    except subprocess.CalledProcessError as exc:
        log.error("下载失败 %s：%s", url, exc.stderr[:200] if exc.stderr else exc)
        return None

    info_files = list(audio_dir.glob("*.info.json"))
    if not info_files:
        return None
    info = json.loads(info_files[-1].read_text(encoding="utf-8"))
    # 评论单独归档，元数据精简后返回
    comments = info.get("comments") or []
    vid = info["id"]
    write_json(comments, comment_dir / f"{vid}.json")
    return {
        "video_id": vid,
        "title": info.get("title", ""),
        "description": info.get("description", ""),
        "views": info.get("view_count", 0),
        "likes": info.get("like_count", 0),
        "upload_date": info.get("upload_date"),
        "creator_id": info.get("channel_id"),
        "creator_name": info.get("uploader"),
        "creator_followers": info.get("channel_follower_count", 0),
        "duration": info.get("duration"),
        "tags": (info.get("tags") or [])[:3],
        "platform": "youtube",
        "audio_path": str(audio_dir / f"{vid}.wav"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="YouTube 普通话视频爬取")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if not _check_yt_dlp():
        return

    cfg = CONFIG["youtube"]
    audio_dir = DATA_RAW / "youtube" / "audio"
    comment_dir = DATA_RAW / "youtube" / "comments"
    audio_dir.mkdir(parents=True, exist_ok=True)
    comment_dir.mkdir(parents=True, exist_ok=True)

    urls: list[str] = []
    for kw in cfg["keywords"]:
        log.info("检索关键词：%s", kw)
        try:
            urls += search_keyword(kw, cfg["results_per_keyword"])
        except Exception as exc:  # noqa: BLE001
            log.error("检索失败 %s：%s", kw, exc)
    urls = list(dict.fromkeys(urls))  # 去重并保序
    if args.limit:
        urls = urls[:args.limit]
    log.info("候选视频 %d 段，开始下载", len(urls))

    interval = CONFIG["rate_limit"]["youtube_request_interval"]
    videos = []
    for i, url in enumerate(urls, 1):
        log.info("[%d/%d] %s", i, len(urls), url)
        meta = fetch_video(url, audio_dir, comment_dir)
        if meta:
            videos.append(meta)
        time.sleep(interval)

    write_json(videos, DATA_RAW / "youtube" / "videos.json")
    log.info("完成，成功 %d 段", len(videos))


if __name__ == "__main__":
    main()
