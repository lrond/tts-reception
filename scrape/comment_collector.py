"""Step 1c：Bilibili 评论与音频抓取。

对 bilibili/videos.json 中（人工筛查后）的每段视频：
  1. 抓取按点赞排序的 Top N 评论 → comments/{video_id}.json
  2. 下载音频为 wav → audio/{video_id}.wav

YouTube 的评论与音频已由 youtube_scraper.py 一并完成，本文件仅处理 Bilibili。

用法：
    python scrape/comment_collector.py
    python scrape/comment_collector.py --videos data/raw/bilibili/videos_curated.json
"""
from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from common.io_utils import (DATA_RAW, ROOT, get_logger, load_yaml, read_json,
                             write_json)

load_dotenv(ROOT / ".env")
log = get_logger("comment_collector")
CONFIG = load_yaml(ROOT / "scrape" / "config.yaml")


def _credential():
    from bilibili_api import Credential
    sessdata = os.getenv("BILIBILI_SESSDATA", "").strip()
    if not sessdata:
        return None
    return Credential(
        sessdata=sessdata,
        bili_jct=os.getenv("BILIBILI_BILI_JCT", "").strip(),
        buvid3=os.getenv("BILIBILI_BUVID3", "").strip(),
    )


async def fetch_comments(bvid: str, top_n: int, credential) -> list[dict]:
    """抓取单视频按点赞排序的 Top N 评论。"""
    from bilibili_api import comment, video
    from bilibili_api.comment import CommentResourceType, OrderType

    v = video.Video(bvid=bvid, credential=credential)
    aid = await v.get_aid()

    collected: list[dict] = []
    page = 1
    interval = CONFIG["rate_limit"]["bilibili_request_interval"]
    while len(collected) < top_n:
        data = await comment.get_comments(
            aid, CommentResourceType.VIDEO, page,
            order=OrderType.LIKE, credential=credential)
        replies = data.get("replies") or []
        if not replies:
            break
        for r in replies:
            collected.append({
                "comment_id": r["rpid"],
                "text": r["content"]["message"],
                "likes": r["like"],
                "replies": r["rcount"],
                "timestamp": r["ctime"],
                "user_level": r["member"]["level_info"]["current_level"],
            })
        page += 1
        time.sleep(interval)
    return collected[:top_n]


def download_audio(bvid: str, audio_dir: Path) -> str | None:
    """用 yt-dlp 下载 Bilibili 视频音频为 wav。"""
    if shutil.which("yt-dlp") is None:
        log.error("未找到 yt-dlp，无法下载音频")
        return None
    url = f"https://www.bilibili.com/video/{bvid}"
    cmd = ["yt-dlp", url, "--extract-audio", "--audio-format", "wav",
           "--paths", f"home:{audio_dir}", "--output", "%(id)s.%(ext)s",
           "--no-playlist"]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=True)
        return str(audio_dir / f"{bvid}.wav")
    except subprocess.CalledProcessError as exc:
        log.error("音频下载失败 %s：%s", bvid, exc)
        return None


async def main_async(videos_path: Path) -> None:
    credential = _credential()
    if credential is None:
        log.error("未配置 Bilibili 凭证，评论抓取需登录态。请填写 .env 后重试。")
        return
    if not videos_path.exists():
        log.error("未找到 %s —— 请先运行 bilibili_scraper.py 并完成人工筛查。",
                  videos_path)
        return

    videos = read_json(videos_path)
    top_n = CONFIG["comments"]["top_n"]
    comment_dir = DATA_RAW / "bilibili" / "comments"
    audio_dir = DATA_RAW / "bilibili" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    for i, v in enumerate(videos, 1):
        bvid = v["video_id"]
        log.info("[%d/%d] %s", i, len(videos), bvid)
        try:
            comments = await fetch_comments(bvid, top_n, credential)
            write_json(comments, comment_dir / f"{bvid}.json")
            v["audio_path"] = download_audio(bvid, audio_dir)
        except Exception as exc:  # noqa: BLE001
            log.error("处理 %s 失败：%s", bvid, exc)

    write_json(videos, videos_path)
    log.info("完成，评论写入 %s", comment_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bilibili 评论与音频抓取")
    parser.add_argument("--videos", type=str,
                        default=str(DATA_RAW / "bilibili" / "videos.json"),
                        help="视频元数据 JSON 路径（建议指向人工筛查后的文件）")
    args = parser.parse_args()
    asyncio.run(main_async(Path(args.videos)))


if __name__ == "__main__":
    main()
