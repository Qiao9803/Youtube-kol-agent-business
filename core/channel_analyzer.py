"""频道数据分析模块 — 计算硬指标并过滤"""

from datetime import datetime, timedelta, timezone
from statistics import median

from core.youtube_api import YouTubeAPI

# Shorts 阈值：时长 <= 60 秒视为 Short
SHORTS_MAX_SECONDS = 60


def analyze_channel(
    yt: YouTubeAPI,
    channel_info: dict,
    *,
    min_videos: int = 10,
    min_videos_2m: int = 2,
    min_median_views: int = 50_000,
    min_engagement_rate: float = 2.5,
    months: int = 6,
    exclude_shorts: bool = True,
) -> dict:
    """对单个频道做全量硬指标分析。

    始终返回 dict:
      - passed=True  时包含完整分析数据
      - passed=False 时包含 reject_reason 和已计算的部分数据
    """
    # 用于收集已计算的部分数据
    partial = {
        "video_count_6m": 0,
        "video_count_2m": 0,
        "median_views": 0,
        "median_engagement_rate": 0.0,
    }

    # 1. 获取最近 N 个月的视频
    try:
        videos = yt.get_recent_videos(
            channel_info["uploads_playlist_id"], months=months
        )
    except Exception:
        return {"passed": False, "reject_reason": "获取视频失败", **partial}

    partial["video_count_6m"] = len(videos)

    if len(videos) < min_videos:
        return {
            "passed": False,
            "reject_reason": f"6个月视频数不足 ({len(videos)}<{min_videos})",
            **partial,
        }

    # 1.5 检查最近 2 个月内的视频数
    cutoff_2m = datetime.now(timezone.utc) - timedelta(days=60)
    videos_2m = [v for v in videos if v["published_at"] >= cutoff_2m]
    partial["video_count_2m"] = len(videos_2m)

    if len(videos_2m) < min_videos_2m:
        return {
            "passed": False,
            "reject_reason": f"2个月视频数不足 ({len(videos_2m)}<{min_videos_2m})",
            **partial,
        }

    # 2. 获取最近 10 条视频的详细数据（播放量、点赞、评论、时长）
    recent = videos[:10]
    video_ids = [v["video_id"] for v in recent]

    try:
        details = yt.get_video_details(video_ids)
    except Exception:
        return {"passed": False, "reject_reason": "获取视频详情失败", **partial}

    # 3. 可选：排除 Shorts
    if exclude_shorts:
        details = [d for d in details if d["duration_seconds"] > SHORTS_MAX_SECONDS]

    if len(details) < 3:
        return {"passed": False, "reject_reason": "有效视频样本不足3条", **partial}

    # 4. 播放量中位数
    views = [d["view_count"] for d in details]
    med_views = median(views)
    partial["median_views"] = int(med_views)

    if med_views < min_median_views:
        return {
            "passed": False,
            "reject_reason": f"播放量中位数不足 ({int(med_views):,}<{min_median_views:,})",
            **partial,
        }

    # 5. 互动率中位数 = (likes + comments) / views * 100
    engagement_rates = []
    for d in details:
        if d["view_count"] > 0:
            rate = (d["like_count"] + d["comment_count"]) / d["view_count"] * 100
            engagement_rates.append(rate)

    if not engagement_rates:
        return {"passed": False, "reject_reason": "无法计算互动率", **partial}

    med_engagement = median(engagement_rates)
    partial["median_engagement_rate"] = round(med_engagement, 2)

    if med_engagement < min_engagement_rate:
        return {
            "passed": False,
            "reject_reason": f"互动率不足 ({med_engagement:.2f}%<{min_engagement_rate}%)",
            **partial,
        }

    # 全部通过
    return {
        "passed": True,
        "reject_reason": "",
        "video_count_6m": len(videos),
        "video_count_2m": len(videos_2m),
        "median_views": int(med_views),
        "median_engagement_rate": round(med_engagement, 2),
        "recent_video_titles": [v["title"] for v in recent],
    }
