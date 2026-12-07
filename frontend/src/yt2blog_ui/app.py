"""Streamlit page: submit a video, follow the job's progress and read the finished post.

Run with `uv run streamlit run src/yt2blog_ui/app.py`.
"""

import time

import streamlit as st

from yt2blog_ui.api_client import BackendClient, BackendError, BlogPost, Job
from yt2blog_ui.config import get_settings

POLL_INTERVAL_SECONDS = 5
# How long a finished step stays on screen with its tick before the next step replaces it.
TICK_SECONDS = 1
# The job ID is kept in the page URL so a refresh or a shared link reopens the same job.
JOB_QUERY_PARAM = "job"

# Text shown for each step the backend reports.
STEP_LABELS = {
    "fetching_video": "🎬 Fetching video details",
    "researching": "🔎 Researching key points",
    "planning": "📋 Planning the blog outline",
    "writing": "✍️ Writing your blog post",
}
QUEUED_LABEL = "⏳ Waiting for a free slot"


@st.cache_resource
def get_client() -> BackendClient:
    """One client per server process, shared by all sessions."""
    return BackendClient(str(get_settings().backend_url))


def start_job(client: BackendClient, video_url: str) -> None:
    if not video_url.strip():
        st.warning("Paste a YouTube link first.")
        return
    try:
        job_id = client.create_job(video_url)
    except BackendError as exc:
        st.error(str(exc))
        return
    st.query_params[JOB_QUERY_PARAM] = job_id
    st.rerun()


def new_post() -> None:
    st.query_params.clear()


def follow_job(client: BackendClient, job: Job) -> None:
    """Show the current step with a spinner until the job finishes.

    A finished step is shown with a tick, then replaced by the next one on the same line.
    """
    line = st.empty()
    st.caption("This usually takes a few minutes. You can keep this page open or come back later.")
    step = job.step
    while not job.is_finished:
        label = STEP_LABELS.get(step or "", QUEUED_LABEL)
        with line.container(), st.spinner(f":small[{label}…]"):
            time.sleep(POLL_INTERVAL_SECONDS)
            try:
                job = client.get_job(job.job_id)
            except BackendError as exc:
                line.error(str(exc))
                return
        if job.step != step:
            # A step that ended because the job failed doesn't get a tick.
            if step in STEP_LABELS and job.status != "failed":
                line.markdown(f":green[:material/check:] :small[{STEP_LABELS[step]}]")
                time.sleep(TICK_SECONDS)
            step = job.step
    # Redraw the whole page: shows the result and re-enables the form.
    st.rerun()


def show_post(post: BlogPost) -> None:
    st.success("Your post is ready.")
    preview, markdown, seo = st.tabs(["Preview", "Markdown", "SEO"])
    with preview:
        st.markdown(post.markdown)
    with markdown:
        # st.code adds a copy button.
        st.code(post.markdown, language="markdown")
    with seo:
        st.markdown("**Title**")
        st.code(post.seo.title, language=None)
        st.markdown("**Meta description**")
        st.code(post.seo.meta_description, language=None)
        st.markdown("**Slug**")
        st.code(post.seo.slug, language=None)
        st.markdown("**Keywords**")
        st.code(", ".join(post.seo.keywords), language=None)

    st.download_button(
        "Download Markdown",
        data=post.markdown,
        file_name=f"{post.seo.slug}.md",
        mime="text/markdown",
    )


def main() -> None:
    st.set_page_config(page_title="YouTube to Blog", page_icon=":material/article:")
    st.title("YouTube to Blog")
    st.caption("Turn a YouTube video into an SEO-ready blog post, checked against web research.")

    client = get_client()
    job: Job | None = None
    job_id = st.query_params.get(JOB_QUERY_PARAM)
    if job_id:
        try:
            job = client.get_job(job_id)
        except BackendError as exc:
            st.error(str(exc))

    # One job at a time per page: starting another would spend quota on a post nobody waits for.
    busy = job is not None and not job.is_finished
    with st.form("new_job"):
        video_url = st.text_input(
            "YouTube video URL",
            placeholder="Paste a YouTube link",
            help="Works with videos that have captions, including auto-generated ones.",
        )
        submitted = st.form_submit_button("Generate post", type="primary", disabled=busy)
    if submitted:
        start_job(client, video_url)

    if job_id is None:
        return
    if job is not None and not job.is_finished:
        follow_job(client, job)
        return
    if job is not None and job.status == "failed":
        st.error(job.error or "The post couldn't be generated. Try again in a few minutes.")
    elif job is not None and job.result is not None:
        show_post(job.result)
    st.button("New post", on_click=new_post)


if __name__ == "__main__":
    main()
