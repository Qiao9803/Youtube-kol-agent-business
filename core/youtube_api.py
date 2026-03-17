"""YouTube Data API v3 封装模块"""

import re
from datetime import datetime, timedelta, timezone
from typing import Optional

from googleapiclient.discovery import build


class YouTubeAPI:
    """封装 YouTube Data API v3 的常用操作"""

    def __init__(self, api_key: str):
        self.youtube = build("youtube", "v3", developerKey=api_key)

    # ------------------------------------------------------------------
    # 频道 ID 解析
    # ------------------------------------------------------------------
    def get_channel_by_handle(self, handle: str) -> Optional[str]:
        """通过 @handle 查找频道 ID，找不到返回 None。"""
        try:
            resp = self.youtube.channels().list(
                forHandle=handle, part="id"
            ).execute()
            items = resp.get("items", [])
            return items[0]["id"] if items else None
        except Exception:
            return None

    def get_channel_by_username(self, username: str) -> Optional[str]:
        """通过用户名查找频道 ID，找不到返回 None。"""
        try:
            resp = self.youtube.channels().list(
                forUsername=username, part="id"
            ).execute()
            items = resp.get("items", [])
            return items[0]["id"] if items else None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # 搜索
    # ------------------------------------------------------------------
    def search_videos(self, query: str, max_pages: int = 1) -> list[str]:
        """用关键词搜索视频，返回去重后的频道 ID 列表。

        每页最多 50 条结果，消耗 100 units/页。
        """
        channel_ids: set[str] = set()
        next_page_token = None

        for _ in range(max_pages):
            request = self.youtube.search().list(
                q=query,
                type="video",
                part="snippet",
                relevanceLanguage="en",
                regionCode="US",
                maxResults=50,
                pageToken=next_page_token,
            )
            response = request.execute()

            for item in response.get("items", []):
                channel_ids.add(item["snippet"]["channelId"])

            next_page_token = response.get("nextPageToken")
            if not next_page_token:
                break

        return list(channel_ids)

    # ------------------------------------------------------------------
    # 频道详情
    # ------------------------------------------------------------------
    def get_channel_details(self, channel_ids: list[str]) -> list[dict]:
        """批量获取频道信息（每次最多 50 个），消耗 1 unit/次。"""
        channels: list[dict] = []

        for i in range(0, len(channel_ids), 50):
            batch = channel_ids[i : i + 50]
            request = self.youtube.channels().list(
                id=",".join(batch),
                part="snippet,statistics,contentDetails",
            )
            response = request.execute()

            for item in response.get("items", []):
                snippet = item["snippet"]
                stats = item["statistics"]
                channels.append(
                    {
                        "channel_id": item["id"],
                        "title": snippet["title"],
                        "description": snippet.get("description", ""),
                        "country": snippet.get("country", ""),
                        "default_language": snippet.get("defaultLanguage", ""),
                        "subscriber_count": int(stats.get("subscriberCount", 0)),
                        "uploads_playlist_id": item["contentDetails"][
                            "relatedPlaylists"
                        ]["uploads"],
                        "thumbnail_url": snippet.get("thumbnails", {})
                        .get("medium", {})
                        .get("url", ""),
                    }
                )

        return channels

    # ------------------------------------------------------------------
    # 频道视频列表
    # ------------------------------------------------------------------
    def get_recent_videos(
        self, uploads_playlist_id: str, months: int = 6
    ) -> list[dict]:
        """获取频道上传列表中最近 N 个月的视频，按发布时间倒序。

        最多取 2 页（100 条），消耗 1 unit/页。
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=months * 30)
        videos: list[dict] = []
        next_page_token = None

        for _ in range(2):  # 最多 2 页
            request = self.youtube.playlistItems().list(
                playlistId=uploads_playlist_id,
                part="snippet,contentDetails",
                maxResults=50,
                pageToken=next_page_token,
            )
            response = request.execute()

            for item in response.get("items", []):
                published_str = item.get("contentDetails", {}).get(
                    "videoPublishedAt"
                ) or item.get("snippet", {}).get("publishedAt", "")
                if not published_str:
                    continue

                published_at = datetime.fromisoformat(
                    published_str.replace("Z", "+00:00")
                )
                if published_at >= cutoff:
                    videos.append(
                        {
                            "video_id": item["contentDetails"]["videoId"],
                            "title": item["snippet"]["title"],
                            "published_at": published_at,
                        }
                    )
                else:
                    # 上传列表按时间倒序，遇到超出范围的即可停止
                    return videos

            next_page_token = response.get("nextPageToken")
            if not next_page_token:
                break

        return videos

    # ------------------------------------------------------------------
    # 视频统计 + 时长
    # ------------------------------------------------------------------
    def get_video_details(self, video_ids: list[str]) -> list[dict]:
        """批量获取视频播放量、点赞、评论和时长（每次最多 50 个），消耗 1 unit/次。"""
        results: list[dict] = []

        for i in range(0, len(video_ids), 50):
            batch = video_ids[i : i + 50]
            request = self.youtube.videos().list(
                id=",".join(batch),
                part="statistics,contentDetails",
            )
            response = request.execute()

            for item in response.get("items", []):
                stats = item["statistics"]
                duration_sec = _parse_duration(
                    item.get("contentDetails", {}).get("duration", "PT0S")
                )
                results.append(
                    {
                        "video_id": item["id"],
                        "view_count": int(stats.get("viewCount", 0)),
                        "like_count": int(stats.get("likeCount", 0)),
                        "comment_count": int(stats.get("commentCount", 0)),
                        "duration_seconds": duration_sec,
                    }
                )

        return results


# ------------------------------------------------------------------
# 工具函数
# ------------------------------------------------------------------
def _parse_duration(iso_duration: str) -> int:
    """将 ISO 8601 时长（如 PT1H2M3S）转为秒数。"""
    match = re.match(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso_duration)
    if not match:
        return 0
    h = int(match.group(1) or 0)
    m = int(match.group(2) or 0)
    s = int(match.group(3) or 0)
    return h * 3600 + m * 60 + s
