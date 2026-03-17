"""内容分类模块 — 使用 DeepSeek API 判断频道是否属于目标赛道"""

import json
from typing import Optional

import openai


def classify_channel(
    client: openai.OpenAI,
    channel_name: str,
    description: str,
    video_titles: list,
    niche_profile: Optional[dict] = None,
) -> dict:
    """调用 DeepSeek 分析频道内容类型。

    当提供 niche_profile 时，使用动态赛道分类（match/none）。
    否则使用旧版硬编码分类（向后兼容）。

    返回示例:
        {"category": "match", "confidence": "high", "reasoning": "该频道主要教..."}
    """

    titles_text = "\n".join(f"- {t}" for t in video_titles[:10])

    if niche_profile:
        signals_text = "\n".join(
            f"- {s}" for s in niche_profile.get("matching_signals", [])
        )
        prompt = f"""你是一位专业的 YouTube 频道分析师。请判断该频道是否属于目标赛道。

## 目标赛道
- 名称: {niche_profile['niche_label']}
- 描述: {niche_profile['niche_description']}
- 匹配信号:
{signals_text}

## 频道信息
- 频道名: {channel_name}
- 频道描述: {description[:1000]}
- 最近视频标题:
{titles_text}

## 要求
- 仔细分析视频标题和频道描述的整体主题
- 不要仅凭个别视频标题判断，要看整体方向
- 只有主要内容明确属于目标赛道时才归类为 match，偶尔提及不算

请严格按以下 JSON 格式返回（不要加 markdown 代码块）:
{{"category": "match|none", "confidence": "high|medium|low", "reasoning": "用中文简要说明理由（一句话）"}}"""
    else:
        # 旧版硬编码分类（兼容）
        prompt = f"""你是一位专业的 YouTube 频道分析师。请根据以下信息判断该频道是否属于目标类型。

## 目标类型
1. **tools_money** — 利用具体工具/软件/AI/App 教观众赚钱或增加收入
2. **side_hustle** — 教副业、创业、自由职业、打造被动收入
3. **both** — 两者兼有
4. **none** — 不属于以上任何类型

## 频道信息
- 频道名: {channel_name}
- 频道描述: {description[:1000]}
- 最近视频标题:
{titles_text}

## 要求
- 仔细分析视频标题和频道描述的整体主题
- 不要仅凭个别视频标题判断，要看整体方向
- 只有主要内容明确属于目标类型时才归类，偶尔提及不算

请严格按以下 JSON 格式返回（不要加 markdown 代码块）:
{{"category": "tools_money|side_hustle|both|none", "confidence": "high|medium|low", "reasoning": "用中文简要说明理由（一句话）"}}"""

    response = client.chat.completions.create(
        model="deepseek-chat",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.choices[0].message.content.strip()

    # 兼容偶尔返回 markdown 代码块的情况
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    try:
        return json.loads(text)
    except (json.JSONDecodeError, IndexError):
        return {
            "category": "none",
            "confidence": "low",
            "reasoning": "AI 返回格式异常，无法解析",
        }
