"""种子频道扩展模块 — 从种子频道 URL 生成搜索关键词和赛道画像"""

import json
import re
from typing import Optional
from urllib.parse import urlparse

import openai
from core.youtube_api import YouTubeAPI


# ---------------------------------------------------------------------------
# URL 解析
# ---------------------------------------------------------------------------

def extract_channel_id(url: str, yt: YouTubeAPI) -> Optional[str]:
    """从各种格式的 YouTube 频道 URL 中提取 channel_id。

    支持格式:
      - https://www.youtube.com/channel/UCxxxx
      - https://www.youtube.com/@handle
      - https://www.youtube.com/c/CustomName
      - https://www.youtube.com/user/Username
    """
    url = url.strip()
    if not url:
        return None

    # 确保有 scheme
    if not url.startswith("http"):
        url = "https://" + url

    parsed = urlparse(url)
    host = parsed.hostname or ""
    if "youtube.com" not in host:
        return None

    path = parsed.path.rstrip("/")

    # /channel/UCxxxx
    m = re.match(r"/channel/(UC[\w-]+)", path)
    if m:
        return m.group(1)

    # /@handle
    m = re.match(r"/@([\w.-]+)", path)
    if m:
        return yt.get_channel_by_handle(m.group(1))

    # /c/CustomName
    m = re.match(r"/c/([\w.-]+)", path)
    if m:
        return yt.get_channel_by_username(m.group(1))

    # /user/Username
    m = re.match(r"/user/([\w.-]+)", path)
    if m:
        return yt.get_channel_by_username(m.group(1))

    return None


# ---------------------------------------------------------------------------
# 种子频道分析
# ---------------------------------------------------------------------------

def analyze_seed_channels(
    yt: YouTubeAPI, channel_ids: list,
) -> list:
    """获取种子频道的详细信息（名称、描述、近期视频标题）。"""
    channels = yt.get_channel_details(channel_ids)
    summaries = []

    for ch in channels:
        titles = []
        try:
            videos = yt.get_recent_videos(
                ch["uploads_playlist_id"], months=6
            )
            titles = [v["title"] for v in videos[:20]]
        except Exception:
            pass

        summaries.append({
            "channel_name": ch["title"],
            "description": ch.get("description", ""),
            "recent_titles": titles,
        })

    return summaries


# ---------------------------------------------------------------------------
# AI 生成关键词 + 赛道画像
# ---------------------------------------------------------------------------

def generate_keywords_and_profile(
    client: openai.OpenAI,
    seed_summaries: list,
    num_keywords: int = 20,
) -> dict:
    """调用 DeepSeek 分析种子频道，生成搜索关键词和赛道画像。

    返回:
        {
            "niche_label": "赛道简称",
            "niche_description": "赛道描述",
            "matching_signals": ["信号1", "信号2", ...],
            "search_queries": ["query1", "query2", ...]
        }
    """
    # 格式化种子频道信息
    seed_text = ""
    for i, s in enumerate(seed_summaries, 1):
        titles_str = "\n".join(f"    - {t}" for t in s["recent_titles"][:15])
        seed_text += (
            f"\n### 频道 {i}: {s['channel_name']}\n"
            f"- 描述: {s['description'][:500]}\n"
            f"- 近期视频标题:\n{titles_str}\n"
        )

    prompt = f"""You are an expert YouTube content analyst. I will provide information about several YouTube channels that represent a specific content niche. Your job is to:

1. Identify the common themes, topics, and content patterns across these channels.
2. Generate {num_keywords} YouTube search queries that would find SIMILAR channels (not the exact same ones). The queries should:
   - Cover different angles and phrasings of the niche topics
   - Include both broad and specific queries
   - Use the kind of language YouTube creators in this niche typically use in titles
   - Be in English (since most YouTube searches are in English)
   - Avoid queries so generic they'd match millions of unrelated channels
3. Define a "niche profile" describing the category these channels belong to.

## Seed Channels:
{seed_text}

Return strictly valid JSON (no markdown code blocks):
{{"niche_label": "short label for this niche in Chinese (e.g. 'AI工具赚钱')", "niche_description": "2-3 sentence description in Chinese of what channels in this niche do", "matching_signals": ["list of content signals in Chinese that indicate a channel belongs to this niche"], "search_queries": ["English query1", "English query2", ...]}}"""

    response = client.chat.completions.create(
        model="deepseek-chat",
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.choices[0].message.content.strip()

    # 兼容 Claude 偶尔返回 markdown 代码块
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    try:
        result = json.loads(text)
    except (json.JSONDecodeError, IndexError):
        result = {
            "niche_label": "未知赛道",
            "niche_description": "AI 未能成功分析种子频道",
            "matching_signals": [],
            "search_queries": [],
        }

    return result
