"""Step 1a：Bilibili 视频检索与元数据爬取。

按 config.yaml 的关键词检索 → 去重 → 输出候选视频元数据。
音频与评论分别由 comment_collector.py 抓取、yt-dlp 风格工具下载。

需要凭证：BILIBILI_SESSDATA / BILIBILI_BILI_JCT / BILIBILI_BUVID3（见 .env.example）。
评论抓取需登录态；公开检索通常无需登录，但限速更严。

用法：
    python scrape/bilibili_scraper.py            # 全量爬取
    python scrape/bilibili_scraper.py --limit 30 # 试运行 30 段（计划 Week 1）
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from common.io_utils import DATA_RAW, ROOT, get_logger, load_yaml, write_json

load_dotenv(ROOT / ".env")
log = get_logger("bilibili_scraper")

CONFIG = load_yaml(ROOT / "scrape" / "config.yaml")


def _get_credential():
    """构建 bilibili-api Credential；缺凭证时返回 None（仅匿名检索）。"""
    sessdata = os.getenv("BILIBILI_SESSDATA", "").strip()
    if not sessdata:
        log.warning("未配置 BILIBILI_SESSDATA —— 仅能匿名检索，评论抓取会受限。"
                    "请在 .env 填入登录 Cookie。")
        return None
    from bilibili_api import Credential
    return Credential(
        sessdata=sessdata,
        bili_jct=os.getenv("BILIBILI_BILI_JCT", "").strip(),
        buvid3=os.getenv("BILIBILI_BUVID3", "").strip(),
    )


async def search_keyword(keyword: str, pages: int, credential) -> list[dict]:
    """检索单个关键词，返回视频元数据列表。"""
    from bilibili_api import search
    from bilibili_api.search import SearchObjectType

    results: list[dict] = []
    interval = CONFIG["rate_limit"]["bilibili_request_interval"]
    for page in range(1, pages + 1):
        data = await search.search_by_type(
            keyword, search_type=SearchObjectType.VIDEO, page=page)
        for item in data.get("result", []):
            results.append({
                "video_id": item.get("bvid"),
                "title": _strip_tags(item.get("title", "")),
                "description": item.get("description", ""),
                "views": item.get("play", 0),
                "likes": item.get("like", 0),
                "upload_date": item.get("pubdate"),
                "creator_id": item.get("mid"),
                "creator_name": item.get("author"),
                "duration": item.get("duration"),
                "tags": item.get("tag", "").split(",")[:3],
                "platform": "bilibili",
                "search_keyword": keyword,
            })
        time.sleep(interval)
    return results


def _strip_tags(text: str) -> str:
    """去掉 Bilibili 检索结果标题里的 <em> 高亮标签。"""
    import re
    return re.sub(r"</?em[^>]*>", "", text)


def _dedupe(videos: list[dict]) -> list[dict]:
    seen, out = set(), []
    for v in videos:
        vid = v["video_id"]
        if vid and vid not in seen:
            seen.add(vid)
            out.append(v)
    return out


async def main_async(limit: int | None) -> None:
    credential = _get_credential()
    cfg = CONFIG["bilibili"]
    pages = max(1, cfg["results_per_keyword"] // 20)  # 每页约 20 条

    all_videos: list[dict] = []
    for kw in cfg["keywords"]:
        log.info("检索关键词：%s", kw)
        try:
            all_videos += await search_keyword(kw, pages, credential)
        except Exception as exc:  # noqa: BLE001 — 单关键词失败不应中断全局
            log.error("关键词 %s 检索失败：%s", kw, exc)

    videos = _dedupe(all_videos)
    log.info("去重后候选视频：%d 段", len(videos))
    if limit:
        videos = videos[:limit]
        log.info("试运行模式，截取前 %d 段", limit)

    out_path = DATA_RAW / "bilibili" / "videos.json"
    write_json(videos, out_path)
    log.info("已写入 %s", out_path)
    log.info("下一步：人工筛查确认 AI 配音 → comment_collector.py 抓评论 + 音频")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bilibili 视频元数据爬取")
    parser.add_argument("--limit", type=int, default=None,
                        help="仅爬取前 N 段（试运行用）")
    args = parser.parse_args()
    asyncio.run(main_async(args.limit))


if __name__ == "__main__":
    main()
