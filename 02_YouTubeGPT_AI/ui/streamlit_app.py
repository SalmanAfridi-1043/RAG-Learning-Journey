import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path so `app.*` imports work from ui/
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from app.main import process_video, stream_question
from app.utils.error_utils import get_friendly_error_message
from app.utils.youtube_utils import extract_video_id
from app.vectorstore.chroma_store import (
    delete_video_chunks,
    get_video_metadata,
    list_processed_videos,
)

logger = logging.getLogger(__name__)

st.set_page_config(page_title="YouTubeGPT AI", page_icon="▶️", layout="wide")

st.markdown(
    """
    <style>
    .block-container {
        max-width: 840px;
        margin: 0 auto;
        padding-top: 3rem;
    }
    [data-testid="stChatInput"] {
        max-width: 840px;
        margin: 0 auto;
    }
    .sidebar-section-heading {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.65;
        margin: 0.75rem 0 0.35rem 0;
    }
    .sidebar-video-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: rgba(128, 128, 128, 0.08);
        border-radius: 10px;
        padding: 0.65rem 0.75rem;
        margin-bottom: 0.5rem;
    }
    .sidebar-video-title {
        font-weight: 600;
        font-size: 0.92rem;
        line-height: 1.3;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        margin-bottom: 0.25rem;
    }
    .sidebar-video-id {
        font-family: monospace;
        font-size: 0.78rem;
        opacity: 0.7;
        margin-bottom: 0.35rem;
    }
    .chat-video-title {
        font-size: 1.15rem;
        font-weight: 600;
        line-height: 1.35;
        margin: 0 0 0.75rem 0;
        padding-bottom: 0.45rem;
        border-bottom: 1px solid rgba(128, 128, 128, 0.25);
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_state() -> None:
    if "current_video_id" not in st.session_state:
        st.session_state.current_video_id = None
    if "current_video" not in st.session_state:
        st.session_state.current_video = None
    if "chats" not in st.session_state:
        st.session_state.chats = {}
    if "url_input" not in st.session_state:
        st.session_state.url_input = ""
    if "is_generating" not in st.session_state:
        st.session_state.is_generating = False
    if "pending_delete_video" not in st.session_state:
        st.session_state.pending_delete_video = None
    if "delete_success_msg" not in st.session_state:
        st.session_state.delete_success_msg = None
    if "show_url_input" not in st.session_state:
        st.session_state.show_url_input = False
    st.session_state.pending_question = None
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


def _select_video(video_id: str, title: str | None = None) -> None:
    st.session_state.current_video_id = video_id
    st.session_state.current_video = {
        "video_id": video_id,
        "title": title or f"YouTube Video ({video_id})",
        "url": f"https://www.youtube.com/watch?v={video_id}",
    }
    if video_id not in st.session_state.chats:
        st.session_state.chats[video_id] = []
    st.session_state.show_url_input = False
    st.session_state.pending_question = None


def _to_langchain_history(messages: list[dict]) -> list:
    history = []
    for msg in messages:
        if msg["role"] == "user":
            history.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            history.append(AIMessage(content=msg["content"]))
    return history


def _clear_url() -> None:
    st.session_state.url_input = ""


_init_state()

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">
          <svg width="40" height="40" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect x="2" y="4" width="36" height="27" rx="8" fill="#FF0000"/>
            <path d="M9 31 L5 37 L15 31 Z" fill="#FF0000"/>
            <polygon points="17,12 17,23 27,17.5" fill="#FFFFFF"/>
          </svg>
          <div style="font-size:1.4rem;font-weight:700;line-height:1.1;">
            <span style="color:#FF0000;">YouTube</span><span>GPT AI</span>
          </div>
        </div>
        <div style="font-size:0.85rem;opacity:0.7;margin-bottom:0.5rem;">
          Chat with any YouTube video.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown('<div class="sidebar-section-heading">PROCESSED VIDEOS</div>', unsafe_allow_html=True)
    try:
        processed_videos = list_processed_videos()
    except Exception as exc:
        logger.exception("Failed to list processed videos.")
        st.error(get_friendly_error_message(exc))
        processed_videos = []

    if processed_videos:
        options = [v["video_id"] for v in processed_videos]
        labels = {
            v["video_id"]: f"{v['title']} ({v['chunk_count']} chunks)"
            for v in processed_videos
        }
        current_idx = (
            options.index(st.session_state.current_video_id)
            if st.session_state.current_video_id in options
            else None
        )
        selected_id = st.selectbox(
            "Select a video",
            options=options,
            index=current_idx,
            format_func=lambda vid: labels.get(vid, vid),
            placeholder="Choose a processed video...",
            key="sidebar_video_select",
            label_visibility="collapsed",
        )
        if selected_id and selected_id != st.session_state.current_video_id:
            meta = next((v for v in processed_videos if v["video_id"] == selected_id), {})
            _select_video(selected_id, meta.get("title"))
            st.rerun()
    else:
        st.info("No processed videos found yet.")

    if st.session_state.current_video:
        cv = st.session_state.current_video
        st.markdown('<div class="sidebar-section-heading">CURRENT VIDEO</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="sidebar-video-card">
              <div class="sidebar-video-title">{cv['title']}</div>
              <div class="sidebar-video-id">{cv['video_id']}</div>
              <a href="{cv['url']}" target="_blank" style="font-size:0.82rem;text-decoration:none;">▶ Watch on YouTube</a>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-heading">ACTIONS</div>', unsafe_allow_html=True)
        if st.button("➕ New video", use_container_width=True):
            st.session_state.show_url_input = True
            st.rerun()
        if st.button("🗑️ Clear conversation", use_container_width=True):
            st.session_state.chats[cv["video_id"]] = []
            st.rerun()
        if st.button("🔄 Reset conversation", use_container_width=True):
            st.session_state.chats[cv["video_id"]] = []
            st.rerun()
        if st.button("🗑️ Delete video", use_container_width=True):
            chunk_count = next(
                (v["chunk_count"] for v in processed_videos if v["video_id"] == cv["video_id"]),
                0,
            )
            st.session_state.pending_delete_video = {
                "video_id": cv["video_id"],
                "title": cv["title"],
                "chunk_count": chunk_count,
            }
            st.rerun()
    else:
        st.caption("Select a video above or paste a URL to view details and actions.")
        st.markdown('<div class="sidebar-section-heading">ACTIONS</div>', unsafe_allow_html=True)
        st.button("🗑️ Delete video", use_container_width=True, disabled=True)

    if st.session_state.pending_delete_video:
        pdv = st.session_state.pending_delete_video
        st.warning(
            f"**{pdv['title']}** (`{pdv['video_id']}`)\n\n"
            f"Chunks to remove: **{pdv['chunk_count']}**\n\n"
            "This removes the stored transcript. You will need to process the video again to chat with it."
        )
        del_col1, del_col2 = st.columns(2)
        with del_col1:
            if st.button("Yes, delete", type="primary", use_container_width=True):
                try:
                    delete_video_chunks(pdv["video_id"])
                    st.session_state.chats.pop(pdv["video_id"], None)
                    if st.session_state.current_video_id == pdv["video_id"]:
                        st.session_state.current_video_id = None
                        st.session_state.current_video = None
                    st.session_state.pending_delete_video = None
                    st.session_state.delete_success_msg = f"Deleted {pdv['title']}."
                    st.rerun()
                except Exception as exc:
                    logger.exception("UI delete_video_chunks failed.")
                    st.error(get_friendly_error_message(exc))
        with del_col2:
            if st.button("Cancel", use_container_width=True):
                st.session_state.pending_delete_video = None
                st.rerun()

    if st.session_state.delete_success_msg:
        st.success(st.session_state.delete_success_msg)
        st.session_state.delete_success_msg = None

    st.divider()
    st.markdown('<div class="sidebar-section-heading">ABOUT</div>', unsafe_allow_html=True)
    st.caption("Powered by OpenRouter and ChromaDB. Answers come only from the video transcript.")

# -----------------------------
# Main Area
# -----------------------------
active_id = st.session_state.current_video_id
is_new_video_mode = bool(st.session_state.show_url_input)
messages = st.session_state.chats.get(active_id, []) if (active_id and not is_new_video_mode) else []
is_chat_mode = bool(active_id and len(messages) > 0 and not is_new_video_mode)

if not is_chat_mode:
    if not active_id or is_new_video_mode:
        st.subheader("What video shall we explore today?")
        st.caption("Paste a YouTube link and ask me anything about it.")
    else:
        st.subheader("What would you like to know about this video?")

    url_col, btn_col, clr_col = st.columns([5.5, 2, 1.5])
    with url_col:
        video_url = st.text_input(
            "YouTube URL",
            key="url_input",
            placeholder="https://www.youtube.com/watch?v=...",
            label_visibility="collapsed",
        )
    with btn_col:
        process_clicked = st.button("Process", type="primary", use_container_width=True)
    with clr_col:
        st.button("✖ Clear", on_click=_clear_url, use_container_width=True)

    if process_clicked:
        if not video_url or not video_url.strip():
            st.warning("Please enter a YouTube URL.")
        else:
            try:
                video_id = extract_video_id(video_url)
                existing = get_video_metadata(video_id)
                if existing is not None:
                    _select_video(video_id, existing.get("title"))
                    st.success(f"Loaded already-processed video: **{st.session_state.current_video['title']}**")
                else:
                    with st.status("Processing YouTube video...", expanded=True) as status:
                        result = process_video(video_url)
                        status.update(label="Video processed!", state="complete", expanded=False)
                    _select_video(video_id, result.get("title"))
                    st.success(f"Ready: **{st.session_state.current_video['title']}**")
            except Exception as exc:
                logger.exception("UI process_video failed.")
                st.error(get_friendly_error_message(exc))

    st.divider()

# -----------------------------
# Chat Area
# -----------------------------
active_id = st.session_state.current_video_id
messages = st.session_state.chats.get(active_id, []) if active_id else []
if not active_id or is_new_video_mode:
    st.info("Select a processed video from the sidebar or paste a YouTube URL above to start chatting.")
else:
    cv = st.session_state.current_video
    st.markdown(
        f'<div class="chat-video-title" title="{cv["title"]}">{cv["title"]}</div>',
        unsafe_allow_html=True,
    )

    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

prompt = st.chat_input(
    "Ask a question about this video...",
    disabled=(active_id is None or is_new_video_mode or st.session_state.is_generating),
)

if prompt is not None:
    if not prompt.strip():
        st.warning("Please enter a non-empty question.")
    elif active_id:
        st.session_state.show_url_input = False
        st.session_state.is_generating = True
        messages = st.session_state.chats.setdefault(active_id, [])
        was_empty = len(messages) == 0
        lc_history = _to_langchain_history(messages)
        messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            full_text = ""
            try:
                with st.spinner("Thinking..."):
                    stream = stream_question(
                        question=prompt,
                        video_id=active_id,
                        chat_history=lc_history,
                    )
                    for chunk in stream:
                        full_text += chunk
                        placeholder.markdown(full_text + "▌")
                placeholder.markdown(full_text)
                if full_text:
                    messages.append({"role": "assistant", "content": full_text})
                    if was_empty:
                        st.session_state.is_generating = False
                        st.rerun()
            except Exception as exc:
                logger.exception("UI stream_question failed.")
                st.error(get_friendly_error_message(exc))
            finally:
                st.session_state.is_generating = False
