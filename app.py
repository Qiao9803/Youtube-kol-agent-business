"""YouTube KOL 挖掘 Agent — Streamlit 主界面"""

import json

import openai
import pandas as pd
import streamlit as st

from core.channel_analyzer import analyze_channel
from core.database import clear_all, get_all_kols, init_db, kol_exists, save_kol
from core.niche_classifier import classify_channel
from core.seed_expander import (
    analyze_seed_channels,
    extract_channel_id,
    generate_keywords_and_profile,
)
from core.youtube_api import YouTubeAPI

# ---------------------------------------------------------------------------
# 初始化
# ---------------------------------------------------------------------------
init_db()

st.set_page_config(page_title="YouTube KOL 挖掘 Agent", page_icon="🔍", layout="wide")

# ---------------------------------------------------------------------------
# 蓝白主题
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* 主背景 */
    .stApp {
        background-color: #f0f4fa;
    }
    /* 侧边栏 */
    section[data-testid="stSidebar"] {
        background-color: #e3eaf5;
    }
    /* 标题样式 */
    .app-header {
        background: linear-gradient(135deg, #1a73e8, #4facfe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 0;
    }
    /* 按钮 */
    .stButton > button[kind="primary"] {
        background-color: #1a73e8 !important;
        border-color: #1a73e8 !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #1558b7 !important;
        border-color: #1558b7 !important;
    }
    /* 进度条 */
    .stProgress > div > div > div {
        background-color: #4facfe !important;
    }
    /* Tab */
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        color: #1a73e8 !important;
        border-bottom-color: #1a73e8 !important;
    }
    /* 指标卡片 */
    [data-testid="stMetric"] {
        background-color: #e3eaf5;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #1a73e8;
    }
</style>
""", unsafe_allow_html=True)

# 国家过滤
BLOCKED_COUNTRIES = {"IN", "BD", "PK", "NP", "LK"}

# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def fmt_num(n):
    """格式化数字: 1234567 -> 1.23M"""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def get_category_label(cat, niche_label=""):
    """兼容新旧分类的标签映射。"""
    legacy = {
        "tools_money": "🔧 工具赚钱",
        "side_hustle": "💼 副业创业",
        "both": "🔧💼 两者兼有",
    }
    if cat in legacy:
        return legacy[cat]
    if cat == "match":
        return f"✅ {niche_label}" if niche_label else "✅ 匹配"
    return "❌ 不符合"


# ---------------------------------------------------------------------------
# 侧边栏 — 配置
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ 配置")

    youtube_api_key = st.text_input(
        "YouTube API Key",
        type="password",
        help="在 Google Cloud Console → API 和服务 → 凭据 中创建",
    )
    claude_api_key = st.text_input(
        "DeepSeek API Key",
        type="password",
        help="在 platform.deepseek.com → API Keys 中获取",
    )

    st.divider()
    st.subheader("🌱 种子频道")
    seed_urls_text = st.text_area(
        "粘贴 YouTube 频道 URL（每行一个，至少 2 个）",
        placeholder="例如:\nhttps://www.youtube.com/@channelname1\nhttps://www.youtube.com/@channelname2\nhttps://www.youtube.com/@channelname3",
        height=150,
    )

    st.divider()
    st.subheader("📐 筛选参数")

    num_keywords = st.number_input(
        "AI 生成关键词数量", value=20, min_value=5, max_value=50, step=5
    )
    min_videos = st.number_input(
        "6 个月内最少视频数", value=10, min_value=1, step=1
    )
    min_videos_2m = st.number_input(
        "2 个月内最少视频数", value=2, min_value=1, step=1
    )
    min_median_views = st.number_input(
        "播放量中位数下限", value=50_000, min_value=1_000, step=5_000
    )
    min_engagement = st.number_input(
        "互动率下限 (%)", value=2.5, min_value=0.1, step=0.5
    )
    exclude_shorts = st.checkbox("排除 Shorts（< 60 秒的视频）", value=True)
    search_pages = st.number_input(
        "每个关键词搜索页数",
        value=1,
        min_value=1,
        max_value=5,
        help="每页最多 50 条结果；更多页 = 更多候选但消耗更多 API 配额",
    )

# ---------------------------------------------------------------------------
# 主页面
# ---------------------------------------------------------------------------
st.markdown('<p class="app-header">🔍 YouTube KOL 挖掘 Agent</p>', unsafe_allow_html=True)
st.caption("粘贴几个种子频道 URL，AI 自动发现更多同赛道优质 YouTuber")

tab_discover, tab_results = st.tabs(["🔍 挖掘", "📊 历史结果"])

# ========================== 挖掘 Tab ==========================
with tab_discover:
    if not youtube_api_key or not claude_api_key:
        st.warning("👈 请先在左侧边栏填写 YouTube API Key 和 DeepSeek API Key")
        st.stop()

    # 解析种子 URL
    seed_urls = [
        u.strip() for u in seed_urls_text.strip().split("\n") if u.strip()
    ] if seed_urls_text else []

    if len(seed_urls) < 2:
        st.warning("👈 请在左侧边栏粘贴至少 2 个种子频道 URL")
        st.stop()

    if st.button("🚀 开始挖掘 KOL", type="primary", use_container_width=True):
        # 初始化 API 客户端
        yt = YouTubeAPI(youtube_api_key)
        claude = openai.OpenAI(
            api_key=claude_api_key,
            base_url="https://api.deepseek.com",
        )

        # ==============================================================
        # 阶段 0: 分析种子频道 → 生成关键词 + 赛道画像
        # ==============================================================
        st.subheader("阶段 1/4 — 分析种子频道")
        status0 = st.empty()

        # 解析 URL → channel_id
        status0.text("正在解析种子频道 URL...")
        seed_channel_ids = []
        for url in seed_urls:
            cid = extract_channel_id(url, yt)
            if cid:
                seed_channel_ids.append(cid)
            else:
                st.warning(f"无法解析频道 URL: {url}")

        if len(seed_channel_ids) < 2:
            st.error("成功解析的种子频道不足 2 个，请检查 URL 后重试")
            st.stop()

        # 获取种子频道详情
        status0.text("正在获取种子频道内容...")
        seed_summaries = analyze_seed_channels(yt, seed_channel_ids)

        # AI 生成关键词 + 赛道画像
        status0.text("AI 正在分析赛道特征并生成搜索关键词...")
        niche_result = generate_keywords_and_profile(
            claude, seed_summaries, num_keywords=num_keywords
        )

        niche_profile = {
            "niche_label": niche_result.get("niche_label", "未知赛道"),
            "niche_description": niche_result.get("niche_description", ""),
            "matching_signals": niche_result.get("matching_signals", []),
        }
        queries = niche_result.get("search_queries", [])

        status0.text(
            f"✅ 赛道: {niche_profile['niche_label']} | 生成 {len(queries)} 个搜索关键词"
        )

        # 展示生成的关键词
        with st.expander("查看 AI 生成的搜索关键词", expanded=False):
            for i, q in enumerate(queries, 1):
                st.text(f"{i}. {q}")

        if not queries:
            st.error("AI 未能生成搜索关键词，请检查种子频道是否有效")
            st.stop()

        # ==============================================================
        # 阶段 1: 搜索候选频道
        # ==============================================================
        st.subheader("阶段 2/4 — 搜索候选频道")
        bar1 = st.progress(0)
        status1 = st.empty()

        all_channel_ids = set()
        for idx, q in enumerate(queries):
            status1.text(f"搜索: {q}")
            try:
                ids = yt.search_videos(q, max_pages=search_pages)
                all_channel_ids.update(ids)
            except Exception as exc:
                st.warning(f"搜索「{q}」失败: {exc}")
            bar1.progress((idx + 1) / len(queries))

        # 排除种子频道本身
        all_channel_ids -= set(seed_channel_ids)

        status1.text(f"✅ 搜索完成，发现 {len(all_channel_ids)} 个候选频道")

        # ==============================================================
        # 阶段 2: 硬指标过滤
        # ==============================================================
        st.subheader("阶段 3/4 — 数据分析与硬指标过滤")
        bar2 = st.progress(0)
        status2 = st.empty()

        # 批量获取频道详情
        channel_list = list(all_channel_ids)
        all_channels = []
        for i in range(0, len(channel_list), 50):
            try:
                details = yt.get_channel_details(channel_list[i : i + 50])
                all_channels.extend(details)
            except Exception as exc:
                st.warning(f"获取频道详情失败: {exc}")

        passed = []  # (channel_info, analysis)
        filtered_out = []  # 被过滤掉的频道列表
        skipped_reasons = {"已入库": 0, "国家": 0, "语言": 0, "指标": 0, "错误": 0}

        for idx, ch in enumerate(all_channels):
            status2.text(f"分析: {ch['title']}  ({idx + 1}/{len(all_channels)})")

            # 跳过已入库
            if kol_exists(ch["channel_id"]):
                skipped_reasons["已入库"] += 1
                bar2.progress((idx + 1) / len(all_channels))
                continue

            # 国家过滤
            if ch.get("country", "") in BLOCKED_COUNTRIES:
                skipped_reasons["国家"] += 1
                filtered_out.append({
                    "channel_name": ch["title"],
                    "channel_url": f"https://www.youtube.com/channel/{ch['channel_id']}",
                    "subscriber_count": ch["subscriber_count"],
                    "country": ch.get("country", "N/A"),
                    "language": ch.get("default_language", "N/A"),
                    "video_count_6m": "-",
                    "median_views": "-",
                    "median_engagement_rate": "-",
                    "reject_reason": f"国家被排除 ({ch.get('country', '')})",
                })
                bar2.progress((idx + 1) / len(all_channels))
                continue

            # 语言过滤：接受 en / es / 未设置（大量频道不设置语言）
            lang = ch.get("default_language", "")
            if lang and lang.split("-")[0] not in ("en", "es"):
                skipped_reasons["语言"] += 1
                filtered_out.append({
                    "channel_name": ch["title"],
                    "channel_url": f"https://www.youtube.com/channel/{ch['channel_id']}",
                    "subscriber_count": ch["subscriber_count"],
                    "country": ch.get("country", "N/A"),
                    "language": lang,
                    "video_count_6m": "-",
                    "median_views": "-",
                    "median_engagement_rate": "-",
                    "reject_reason": f"语言不符 ({lang})",
                })
                bar2.progress((idx + 1) / len(all_channels))
                continue

            # 硬指标分析
            try:
                # 西班牙语频道要求更高门槛（播放量 2 倍）
                views_threshold = min_median_views
                if lang.startswith("es"):
                    views_threshold = min_median_views * 2

                analysis = analyze_channel(
                    yt,
                    ch,
                    min_videos=min_videos,
                    min_videos_2m=min_videos_2m,
                    min_median_views=views_threshold,
                    min_engagement_rate=min_engagement,
                    exclude_shorts=exclude_shorts,
                )
                if analysis["passed"]:
                    passed.append((ch, analysis))
                else:
                    skipped_reasons["指标"] += 1
                    filtered_out.append({
                        "channel_name": ch["title"],
                        "channel_url": f"https://www.youtube.com/channel/{ch['channel_id']}",
                        "subscriber_count": ch["subscriber_count"],
                        "country": ch.get("country", "N/A"),
                        "language": ch.get("default_language", "N/A"),
                        "video_count_6m": analysis.get("video_count_6m", 0),
                        "median_views": analysis.get("median_views", 0),
                        "median_engagement_rate": analysis.get("median_engagement_rate", 0),
                        "reject_reason": analysis.get("reject_reason", "指标不达标"),
                    })
            except Exception:
                skipped_reasons["错误"] += 1

            bar2.progress((idx + 1) / len(all_channels))

        skip_detail = " | ".join(f"{k}: {v}" for k, v in skipped_reasons.items() if v)
        status2.text(
            f"✅ 分析完成，{len(passed)} 个频道通过硬指标"
            + (f"（跳过原因 → {skip_detail}）" if skip_detail else "")
        )

        # 展示被过滤掉的频道
        if filtered_out:
            with st.expander(f"查看被过滤掉的频道（{len(filtered_out)} 个）", expanded=False):
                df_filtered = pd.DataFrame(filtered_out)
                # 格式化数字列
                df_filtered["subs_fmt"] = df_filtered["subscriber_count"].apply(
                    lambda x: fmt_num(x) if isinstance(x, (int, float)) else "-"
                )
                df_filtered["views_fmt"] = df_filtered["median_views"].apply(
                    lambda x: fmt_num(x) if isinstance(x, (int, float)) and x > 0 else "-"
                )
                df_filtered["engagement_fmt"] = df_filtered["median_engagement_rate"].apply(
                    lambda x: f"{x}%" if isinstance(x, (int, float)) and x > 0 else "-"
                )

                st.dataframe(
                    df_filtered[
                        [
                            "channel_name",
                            "subs_fmt",
                            "video_count_6m",
                            "views_fmt",
                            "engagement_fmt",
                            "country",
                            "language",
                            "reject_reason",
                            "channel_url",
                        ]
                    ].rename(
                        columns={
                            "channel_name": "频道名",
                            "subs_fmt": "粉丝数",
                            "video_count_6m": "6个月视频数",
                            "views_fmt": "播放量中位数",
                            "engagement_fmt": "互动率",
                            "country": "国家",
                            "language": "语言",
                            "reject_reason": "过滤原因",
                            "channel_url": "频道链接",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "频道链接": st.column_config.LinkColumn("频道链接"),
                    },
                )

        # ==============================================================
        # 阶段 3: AI 动态分类
        # ==============================================================
        st.subheader("阶段 4/4 — AI 内容分类")
        bar3 = st.progress(0)
        status3 = st.empty()

        new_kols = []

        for idx, (ch, analysis) in enumerate(passed):
            status3.text(f"AI 分析: {ch['title']}  ({idx + 1}/{len(passed)})")

            try:
                result = classify_channel(
                    claude,
                    ch["title"],
                    ch["description"],
                    analysis["recent_video_titles"],
                    niche_profile=niche_profile,
                )

                if result.get("category") == "match":
                    kol_data = {
                        "channel_id": ch["channel_id"],
                        "channel_name": ch["title"],
                        "channel_url": f"https://www.youtube.com/channel/{ch['channel_id']}",
                        "country": ch.get("country", "N/A"),
                        "language": ch.get("default_language", "N/A"),
                        "subscriber_count": ch["subscriber_count"],
                        "video_count_6m": analysis["video_count_6m"],
                        "median_views": analysis["median_views"],
                        "median_engagement_rate": analysis["median_engagement_rate"],
                        "category": "match",
                        "confidence": result.get("confidence", ""),
                        "reasoning": result.get("reasoning", ""),
                        "recent_titles": json.dumps(
                            analysis["recent_video_titles"], ensure_ascii=False
                        ),
                        "thumbnail_url": ch.get("thumbnail_url", ""),
                    }
                    save_kol(kol_data)
                    new_kols.append(kol_data)
            except Exception as exc:
                st.warning(f"分类「{ch['title']}」失败: {exc}")

            bar3.progress((idx + 1) / max(len(passed), 1))

        status3.text(f"✅ 分类完成，新发现 {len(new_kols)} 个合格 KOL")

        # ==============================================================
        # 展示本次结果
        # ==============================================================
        if new_kols:
            st.success(
                f"🎉 本次挖掘完成！新发现 {len(new_kols)} 个"
                f"「{niche_profile['niche_label']}」赛道 KOL"
            )
            df = pd.DataFrame(new_kols)
            df["category_label"] = df["category"].apply(
                lambda c: get_category_label(c, niche_profile["niche_label"])
            )
            df["subs_fmt"] = df["subscriber_count"].apply(fmt_num)
            df["views_fmt"] = df["median_views"].apply(fmt_num)

            st.dataframe(
                df[
                    [
                        "channel_name",
                        "subs_fmt",
                        "video_count_6m",
                        "views_fmt",
                        "median_engagement_rate",
                        "category_label",
                        "confidence",
                        "country",
                        "channel_url",
                    ]
                ].rename(
                    columns={
                        "channel_name": "频道名",
                        "subs_fmt": "粉丝数",
                        "video_count_6m": "6个月视频数",
                        "views_fmt": "播放量中位数",
                        "median_engagement_rate": "互动率%",
                        "category_label": "分类",
                        "confidence": "置信度",
                        "country": "国家",
                        "channel_url": "频道链接",
                    }
                ),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "频道链接": st.column_config.LinkColumn("频道链接"),
                },
            )
        else:
            st.info(
                "本次未发现新的合格 KOL。可尝试：\n"
                "- 添加更多种子频道\n"
                "- 降低播放量或互动率门槛\n"
                "- 增加搜索页数"
            )

# ========================== 历史结果 Tab ==========================
with tab_results:
    kols = get_all_kols()

    if not kols:
        st.info("暂无数据，请先到「🔍 挖掘」页面启动搜索")
        st.stop()

    st.metric("累计发现 KOL", len(kols))

    df = pd.DataFrame(kols)
    df["category_label"] = df["category"].apply(get_category_label)

    # 筛选控件
    col1, col2, col3 = st.columns(3)
    with col1:
        all_cats = df["category_label"].dropna().unique().tolist()
        cat_filter = st.multiselect("分类筛选", options=all_cats, default=all_cats)
    with col2:
        all_confs = df["confidence"].dropna().unique().tolist()
        conf_filter = st.multiselect("置信度筛选", options=all_confs, default=all_confs)
    with col3:
        sort_map = {
            "播放量中位数": "median_views",
            "粉丝数": "subscriber_count",
            "互动率": "median_engagement_rate",
        }
        sort_label = st.selectbox("排序方式", list(sort_map.keys()))
        sort_col = sort_map[sort_label]

    filtered = df[
        (df["category_label"].isin(cat_filter)) & (df["confidence"].isin(conf_filter))
    ].sort_values(sort_col, ascending=False)

    # 格式化
    filtered["subs_fmt"] = filtered["subscriber_count"].apply(fmt_num)
    filtered["views_fmt"] = filtered["median_views"].apply(fmt_num)

    st.dataframe(
        filtered[
            [
                "channel_name",
                "subs_fmt",
                "video_count_6m",
                "views_fmt",
                "median_engagement_rate",
                "category_label",
                "confidence",
                "reasoning",
                "country",
                "channel_url",
            ]
        ].rename(
            columns={
                "channel_name": "频道名",
                "subs_fmt": "粉丝数",
                "video_count_6m": "6个月视频数",
                "views_fmt": "播放量中位数",
                "median_engagement_rate": "互动率%",
                "category_label": "分类",
                "confidence": "置信度",
                "reasoning": "AI 理由",
                "country": "国家",
                "channel_url": "频道链接",
            }
        ),
        use_container_width=True,
        hide_index=True,
        column_config={
            "频道链接": st.column_config.LinkColumn("频道链接"),
        },
    )

    # 导出
    st.divider()
    col_csv, col_xlsx, col_clear = st.columns([2, 2, 1])

    with col_csv:
        csv_data = filtered.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📥 导出 CSV",
            csv_data,
            "kol_results.csv",
            "text/csv",
            use_container_width=True,
        )

    with col_xlsx:
        import io

        buf = io.BytesIO()
        filtered.to_excel(buf, index=False, engine="openpyxl")
        st.download_button(
            "📥 导出 Excel",
            buf.getvalue(),
            "kol_results.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    with col_clear:
        if st.button("🗑️ 清空数据", use_container_width=True):
            clear_all()
            st.rerun()
