import base64
import binascii
import csv
import hashlib
import io
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import streamlit as st
from PIL import Image, UnidentifiedImageError

from api_client.client import ApiClient, ApiClientError
from components.metrics_provenance import (
    has_valid_aggregate_metrics,
    is_valid_metric_value,
    parse_evaluation_provenance,
)
from components.ui import (
    render_detection_result,
    render_footer,
    render_metric_card,
    render_page_heading,
    render_placeholder,
)


VIDEO_MIME_TYPES = {
    ".avi": "video/x-msvideo",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".mp4": "video/mp4",
}
CSV_FORMULA_PREFIXES = ("=", "+", "-", "@")


def _csv_safe_filename(filename: str) -> str:
    if filename.lstrip(" \t\r\n").startswith(CSV_FORMULA_PREFIXES):
        return "'" + filename
    return filename


@st.cache_data(ttl=15, max_entries=64, show_spinner=False)
def _load_history_page(
    _client: ApiClient,
    user_id: int,
    page,
    page_size,
    detection_type=None,
    predicted_class=None,
    status=None,
    filename=None,
):
    return _client.get_history(
        page=page,
        page_size=page_size,
        detection_type=detection_type,
        predicted_class=predicted_class,
        status=status,
        filename=filename,
    )


@st.cache_data(ttl=300, max_entries=16, show_spinner=False)
def _load_metrics(_client: ApiClient, user_id: int, model_name=None):
    return _client.get_metrics(model_name)


@st.cache_data(ttl=30, max_entries=4, show_spinner=False)
def _load_models(_client: ApiClient, user_id: int):
    return _client.get_models()


@st.cache_data(ttl=15, max_entries=4, show_spinner=False)
def _load_analysis_counts(_client: ApiClient, user_id: int):
    image_count = _client.get_history(
        page=1,
        page_size=1,
        detection_type="IMAGE",
        status="SUCCESS",
    )["total"]
    video_count = _client.get_history(
        page=1,
        page_size=1,
        detection_type="VIDEO",
        status="SUCCESS",
    )["total"]
    return image_count, video_count


def clear_authenticated_caches() -> None:
    _load_history_page.clear()
    _load_metrics.clear()
    _load_models.clear()
    _load_analysis_counts.clear()


def _authenticated_client() -> ApiClient:
    client = st.session_state.get("authenticated_api_client")
    if not isinstance(client, ApiClient):
        raise ApiClientError("Sign in is required to access the workspace.")
    return client


def _current_user_id() -> int:
    user = st.session_state.get("authenticated_user")
    if not isinstance(user, dict) or not isinstance(user.get("id"), int):
        raise ApiClientError("Sign in is required to access the workspace.")
    return user["id"]


def _navigate_to(page):
    st.session_state["project_navigation"] = page


def _clear_image_upload():
    current_version = st.session_state.get("image_upload_version", 0)
    st.session_state["image_upload_version"] = current_version + 1
    st.session_state.pop("image_analysis", None)


def _clear_video_upload():
    current_version = st.session_state.get("video_upload_version", 0)
    st.session_state["video_upload_version"] = current_version + 1
    st.session_state.pop("video_analysis", None)


def _decode_gradcam_image(encoded_image):
    image_bytes = base64.b64decode(encoded_image, validate=True)
    with Image.open(BytesIO(image_bytes)) as image:
        return image.copy()


def _run_image_analysis(payload, signature, filename):
    try:
        with st.spinner("Sending image to the model service and generating Grad-CAM..."):
            result = _authenticated_client().detect_image(
                filename,
                payload,
                str(uuid4()),
            )
        _load_analysis_counts.clear()
        _load_history_page.clear()
        st.session_state["image_analysis"] = {
            "signature": signature,
            "response": result,
        }
    except ApiClientError as error:
        _load_history_page.clear()
        st.session_state.pop("image_analysis", None)
        st.error(str(error))


def _run_video_analysis(uploaded_file, signature):
    try:
        with st.spinner("Sending video to the model service for sampled-frame analysis..."):
            result = _authenticated_client().detect_video(
                uploaded_file.name,
                uploaded_file.getvalue(),
                str(uuid4()),
            )
        _load_analysis_counts.clear()
        _load_history_page.clear()
        st.session_state["video_analysis"] = {
            "signature": signature,
            "response": result,
        }
    except ApiClientError as error:
        _load_history_page.clear()
        st.session_state.pop("video_analysis", None)
        st.error(str(error))


def render_home_page():
    api_error = None
    try:
        client = _authenticated_client()
        user_id = _current_user_id()
        image_count, video_count = _load_analysis_counts(client, user_id)
        models = {
            model["task"]: model
            for model in _load_models(client, user_id)
        }
        image_model_status = (
            "Available" if models.get("IMAGE", {}).get("available") else "Unavailable"
        )
        video_model_status = (
            "Available" if models.get("VIDEO", {}).get("available") else "Unavailable"
        )
    except ApiClientError as error:
        image_count = video_count = "—"
        image_model_status = video_model_status = "API unavailable"
        api_error = str(error)

    st.markdown(
        """
        <div class="hero">
          <div class="hero-copy">
            <div class="eyebrow">AI-ASSISTED MEDIA AUTHENTICITY</div>
            <h1>Deepfake Image &amp; Video Detection</h1>
            <p>
              A digital forensics workspace with MobileNetV2 image inference and
              sampled-frame CNN video review.
            </p>
            <span class="soft-pill">LOCAL ANALYSIS &nbsp;·&nbsp; RESULTS FROM THE PROJECT MODEL</span>
          </div>
          <svg class="hero-visual" viewBox="0 0 300 260" role="img" aria-label="Abstract digital media shield">
            <defs>
              <linearGradient id="shieldFill" x1="0" x2="1" y1="0" y2="1">
                <stop offset="0" stop-color="#55d5ed" stop-opacity=".2"/>
                <stop offset="1" stop-color="#a98aff" stop-opacity=".15"/>
              </linearGradient>
              <linearGradient id="shieldStroke" x1="0" x2="1">
                <stop offset="0" stop-color="#57d8ef"/>
                <stop offset="1" stop-color="#a78bfa"/>
              </linearGradient>
            </defs>
            <circle cx="150" cy="130" r="104" fill="none" stroke="#8ac8ff" stroke-opacity=".16"/>
            <circle cx="150" cy="130" r="82" fill="none" stroke="#a78bfa" stroke-opacity=".25" stroke-dasharray="3 8"/>
            <path d="M150 47 211 69v54c0 42-25 71-61 91-36-20-61-49-61-91V69z"
              fill="url(#shieldFill)" stroke="url(#shieldStroke)" stroke-width="2"/>
            <path d="m122 128 19 19 39-43" fill="none" stroke="#c6f7ff" stroke-linecap="round"
              stroke-linejoin="round" stroke-width="6"/>
            <path d="M29 130h25m192 0h25M150 8v22m0 200v22" stroke="#74d9f3" stroke-opacity=".55"/>
            <circle cx="54" cy="130" r="3" fill="#67d5f4"/><circle cx="246" cy="130" r="3" fill="#a78bfa"/>
          </svg>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-title">Forensics overview</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Persisted detections and model availability from the local API; no sample metrics are fabricated.</div>',
        unsafe_allow_html=True,
    )
    columns = st.columns(4)
    cards = [
        ("▧", "Images analyzed", str(image_count), "Saved successful analyses"),
        ("▷", "Videos analyzed", str(video_count), "Saved successful analyses"),
        ("⌁", "Image model", image_model_status, "MobileNetV2 · API status"),
        ("▣", "Video model", video_model_status, "Custom CNN · API status"),
    ]
    for column, card in zip(columns, cards):
        with column:
            render_metric_card(*card)
    if api_error:
        st.warning(api_error)

    st.markdown('<div class="section-title">Start an analysis</div>', unsafe_allow_html=True)
    image_col, video_col = st.columns(2)
    with image_col:
        st.markdown(
            '<div class="info-card"><h3>▧ &nbsp; Image authenticity</h3>'
            '<p>Upload an image, inspect its preview, and run the configured MobileNetV2 model.</p></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Open image detection",
            type="primary",
            on_click=_navigate_to,
            args=("Image Detection",),
            key="home_image_navigation",
            width="stretch",
        )
    with video_col:
        st.markdown(
            '<div class="info-card"><h3>▷ &nbsp; Video forensics</h3>'
            '<p>Preview a clip and run the existing face/frame sampling analysis.</p></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Open video detection",
            on_click=_navigate_to,
            args=("Video Detection",),
            key="home_video_navigation",
            width="stretch",
        )

    st.markdown('<div class="section-title">Analysis workflow</div>', unsafe_allow_html=True)
    workflow = st.columns(3)
    steps = [
        ("01 / INTAKE", "Select media", "Choose a supported image or video file."),
        ("02 / INFERENCE", "Run the configured model", "MobileNetV2 analyzes images; the local custom CNN analyzes sampled video faces."),
        ("03 / REVIEW", "Inspect real outputs", "See the model result and confidence; completed runs are saved in database history."),
    ]
    for column, (eyebrow, title, description) in zip(workflow, steps):
        with column:
            st.markdown(
                f'<div class="info-card workflow-step"><div class="eyebrow">{eyebrow}</div>'
                f"<h3>{title}</h3><p>{description}</p></div>",
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-title">Technology &amp; model</div>', unsafe_allow_html=True)
    tech_left, tech_right = st.columns(2)
    with tech_left:
        st.markdown(
            """
            <div class="info-card">
              <div class="eyebrow">IMAGE DETECTION</div>
              <h3>MobileNetV2</h3>
              <p>The configured TensorFlow / Keras checkpoint accepts RGB 224 × 224 images
              and uses MobileNetV2-specific preprocessing.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with tech_right:
        st.markdown(
            """
            <div class="info-card">
              <div class="eyebrow">PROJECT TOOLKIT</div>
              <h3>MobileNetV2 · CNN · OpenCV</h3>
              <p>Image inference uses the configured MobileNetV2 checkpoint. Video inference
              uses the local custom CNN with OpenCV face detection and sampled frames.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    render_footer()


def render_image_detection_page():
    render_page_heading(
        "Image detection",
        "Preview an image, then classify it with the trained MobileNetV2 model through the local API.",
        "MOBILENETV2 IMAGE ANALYSIS",
    )
    st.markdown(
        '<div class="upload-caption">Drop a file below or browse your device · JPG, JPEG, or PNG · up to 25 MB</div>',
        unsafe_allow_html=True,
    )
    upload_version = st.session_state.setdefault("image_upload_version", 0)
    upload_key = f"image_upload_{upload_version}"
    uploaded_file = st.file_uploader(
        "Select an image",
        type=["jpg", "jpeg", "png"],
        max_upload_size=25,
        label_visibility="collapsed",
        key=upload_key,
    )
    if uploaded_file is None:
        st.markdown(
            '<div class="notice">MobileNetV2 input: RGB image resized to 224 × 224, then normalized '
            'with the architecture-specific preprocess_input function.</div>',
            unsafe_allow_html=True,
        )
        render_placeholder(
            "▧",
            "Image preview",
            "Upload a JPG, JPEG, or PNG image to preview it before analysis.",
        )
        render_footer()
        return

    payload = uploaded_file.getvalue()
    signature = hashlib.sha256(payload).hexdigest()
    try:
        with Image.open(BytesIO(payload)) as uploaded_image:
            image = uploaded_image.convert("RGB")
    except (
        Image.DecompressionBombError,
        UnidentifiedImageError,
        OSError,
        ValueError,
    ) as error:
        st.error("This file could not be decoded as a valid JPG, JPEG, or PNG image.")
        with st.expander("Technical details"):
            st.code(f"{type(error).__name__}: {error}")
        st.button(
            "Clear image",
            on_click=_clear_image_upload,
            key="clear_invalid_image",
        )
        render_footer()
        return

    preview_col, analysis_col = st.columns([1.15, 1])
    with preview_col:
        st.markdown('<div class="section-title">Selected image</div>', unsafe_allow_html=True)
        st.image(
            image,
            caption=uploaded_file.name,
            alt=f"Preview of the uploaded image {uploaded_file.name}",
            width="stretch",
        )
        st.caption(f"{len(payload) / 1024:.1f} KB · Ready for analysis")
    with analysis_col:
        st.markdown('<div class="section-title">Analysis controls</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="info-card"><h3>MobileNetV2 inference</h3>'
            '<p>RGB · 224 × 224 · MobileNetV2 preprocess_input · FastAPI</p></div>',
            unsafe_allow_html=True,
        )
        analyze_col, clear_col = st.columns([1.2, 1])
        with analyze_col:
            analyze_clicked = st.button(
                "Analyze image",
                type="primary",
                key="analyze_image",
                width="stretch",
            )
        with clear_col:
            st.button(
                "Clear image",
                on_click=_clear_image_upload,
                key="clear_image",
                width="stretch",
            )
        if analyze_clicked:
            st.session_state.pop("image_analysis", None)
            _run_image_analysis(payload, signature, uploaded_file.name)

        analysis = st.session_state.get("image_analysis")
        if analysis and analysis.get("signature") == signature:
            response = analysis["response"]
            result = response["predicted_class"]
            result_class = "real" if result == "REAL" else "fake"
            result_icon = "✓" if result == "REAL" else "×"
            icon_color = "#63e3bd" if result == "REAL" else "#ff91a9"
            st.markdown(
                f"""
                <div class="result-card {result_class}">
                  <div style="display:flex;align-items:center;gap:.85rem">
                    <span aria-hidden="true" style="display:grid;place-items:center;width:42px;height:42px;
                      border:1px solid {icon_color};border-radius:12px;color:{icon_color};font-size:1.35rem">
                      {result_icon}
                    </span>
                    <div>
                      <div class="result-label">MOBILENETV2 IMAGE RESULT</div>
                      <div class="result-title">{result}</div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            render_detection_result(
                result,
                response["prediction_score"],
                confidence_label="Predicted-class model confidence",
            )
            st.caption(f"Model: {response['model_name']}")
            if response.get("raw_sigmoid_output") is not None:
                st.caption(
                    "Raw sigmoid output for REAL (class 1): "
                    f"{response['raw_sigmoid_output'] * 100:.2f}%"
                )
        else:
            st.caption("No result yet. Choose Analyze image to run MobileNetV2 through the API.")

    analysis = st.session_state.get("image_analysis")
    if analysis and analysis.get("signature") == signature:
        response = analysis["response"]
        st.markdown(
            '<div class="section-title">AI Explainability – Visual Analysis</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"Grad-CAM visualization for the model’s **{response['predicted_class']}** prediction. "
            "It highlights image regions that influenced this prediction; it does not "
            "identify exact manipulated pixels or prove that an image was edited."
        )

        explanation = response.get("explanation")
        if explanation:
            try:
                heatmap_bytes = base64.b64decode(
                    explanation["heatmap_png_base64"],
                    validate=True,
                )
                heatmap_image = _decode_gradcam_image(
                    explanation["heatmap_png_base64"]
                )
                overlay_image = _decode_gradcam_image(
                    explanation["overlay_png_base64"]
                )
            except (
                binascii.Error,
                OSError,
                UnidentifiedImageError,
                ValueError,
            ) as error:
                st.warning("The API returned an unreadable Grad-CAM visualization.")
                st.caption(f"Visualization error: {type(error).__name__}")
            else:
                original_col, heatmap_col, overlay_col = st.columns(3)
                with original_col:
                    st.markdown("**Original Image**")
                    st.image(
                        image,
                        alt="Uploaded image used as the Grad-CAM reference",
                        width="stretch",
                    )
                with heatmap_col:
                    st.markdown("**Grad-CAM Heatmap**")
                    st.image(
                        heatmap_image,
                        alt="Grad-CAM heatmap with stronger relative activation shown in warmer colors",
                        width="stretch",
                    )
                with overlay_col:
                    st.markdown("**Heatmap Overlay**")
                    st.image(
                        overlay_image,
                        alt="Uploaded image overlaid with its Grad-CAM activation heatmap",
                        width="stretch",
                    )

                st.markdown(
                    """
                    <div style="margin:.75rem 0 .45rem">
                      <div style="height:10px;border-radius:99px;
                        background:linear-gradient(90deg,#203b9b 0%,#19b8d2 35%,#f2df4c 68%,#d63232 100%)">
                      </div>
                      <div style="display:flex;justify-content:space-between;margin-top:.35rem;
                        color:#91a1bb;font-size:.75rem">
                        <span>Weaker relative activation</span>
                        <span>Stronger relative activation</span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Activation is relative within this image. Grad-CAM layer: "
                    f"{explanation['layer']}."
                )
                st.download_button(
                    "Download Grad-CAM heatmap",
                    data=heatmap_bytes,
                    file_name="gradcam_heatmap.png",
                    mime="image/png",
                    key="download_gradcam_heatmap",
                )
        else:
            st.warning(
                "The classification result is available, but Grad-CAM could not be "
                "generated for this image."
            )
            if response.get("explanation_error"):
                st.caption(
                    "Grad-CAM generation error: "
                    f"{response['explanation_error']}"
                )
    render_footer()


def render_video_detection_page():
    render_page_heading(
        "Video detection",
        "The FastAPI service samples video frames, detects faces, and aggregates the existing CNN scores into a clip-level result.",
        "VIDEO ANALYSIS",
    )
    st.markdown(
        '<div class="upload-caption">Drop a file below or browse your device · MP4, MOV, AVI, or MKV · up to 200 MB</div>',
        unsafe_allow_html=True,
    )
    upload_version = st.session_state.setdefault("video_upload_version", 0)
    uploaded_file = st.file_uploader(
        "Select a video",
        type=["mp4", "mov", "avi", "mkv"],
        max_upload_size=200,
        label_visibility="collapsed",
        key=f"video_upload_{upload_version}",
    )
    if uploaded_file is None:
        st.markdown(
            '<div class="notice">Frame-level visualizations are not currently returned by the video '
            'inference function. Clip verdict and aggregate temporal signals are implemented.</div>',
            unsafe_allow_html=True,
        )
        render_placeholder(
            "▷",
            "Video preview",
            "Select a supported clip to preview it and enable the existing video analysis pipeline.",
        )
        st.markdown('<div class="section-title">Analysis capabilities</div>', unsafe_allow_html=True)
        _render_video_capability_cards()
        render_footer()
        return

    payload = uploaded_file.getvalue()
    signature = hashlib.sha256(payload).hexdigest()
    preview_col, analysis_col = st.columns([1.15, 1])
    with preview_col:
        st.markdown('<div class="section-title">Clip preview</div>', unsafe_allow_html=True)
        video_format = VIDEO_MIME_TYPES.get(Path(uploaded_file.name).suffix.lower(), "video/mp4")
        st.video(
            payload,
            format=video_format,
            alt=f"Preview player for the uploaded video {uploaded_file.name}",
            width="stretch",
        )
        st.caption("Video audio is not analyzed or transcribed; the detector scores sampled face frames.")
        st.caption(f"{uploaded_file.name} · {len(payload) / (1024 * 1024):.2f} MB")
    with analysis_col:
        st.markdown('<div class="section-title">Run video analysis</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="info-card"><h3>Sampled-frame CNN analysis</h3>'
            '<p>The current pipeline samples frames at a fixed interval, detects faces, '
            'and reports an aggregate result through the local FastAPI service.</p></div>',
            unsafe_allow_html=True,
        )
        analyze_col, clear_col = st.columns([1.2, 1])
        with analyze_col:
            analyze_clicked = st.button(
                "Analyze video",
                type="primary",
                key="analyze_video",
                width="stretch",
            )
        with clear_col:
            st.button(
                "Choose another",
                on_click=_clear_video_upload,
                key="clear_video",
                width="stretch",
            )
        if analyze_clicked:
            st.session_state.pop("video_analysis", None)
            _run_video_analysis(uploaded_file, signature)

        analysis = st.session_state.get("video_analysis")
        if analysis and analysis.get("signature") == signature:
            response = analysis["response"]
            render_detection_result(
                response["predicted_class"],
                response["prediction_score"],
                confidence_label="Aggregate predicted-class clip score",
            )
            st.markdown('<div class="section-title">Clip-level signals</div>', unsafe_allow_html=True)
            metrics = st.columns(2)
            for column, label, value in zip(
                metrics,
                ("Face detections", "Across-face score spread"),
                (
                    str(response["face_detections"]),
                    f'{response["score_variation"]:.4f}',
                ),
            ):
                with column:
                    st.metric(label, value)
            st.caption(
                "Score spread summarizes detected-face outputs; faces are not "
                "tracked across frames, so it is not temporal evidence."
            )
            st.caption(
                f"Model: {response['model_name']} · "
                f"Processing time: {response['processing_time']:.2f} seconds"
            )
        else:
            st.caption("No result yet. Start analysis when you're ready.")

    st.markdown('<div class="section-title">Frame-level review</div>', unsafe_allow_html=True)
    render_placeholder(
        "▦",
        "Frame gallery planned",
        "The current inference function returns aggregate clip metrics, not individual frame previews or frame-by-frame predictions.",
    )
    _render_video_capability_cards()
    render_footer()


def _render_video_capability_cards():
    implemented, planned = st.columns(2)
    with implemented:
        st.markdown(
            """
            <div class="info-card">
              <div class="eyebrow">IMPLEMENTED</div>
              <h3>Face sampling &amp; clip-level result</h3>
              <p>OpenCV frame sampling, face detection, model scoring, and aggregate temporal signals.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with planned:
        st.markdown(
            """
            <div class="info-card">
              <div class="eyebrow">PLANNED</div>
              <h3>Frame gallery &amp; per-frame scores</h3>
              <p>Visual frame thumbnails and frame-level results require extending the current inference output.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_task_evaluation(task: str, evaluations: list[tuple[dict, dict]]) -> None:
    task_title = "Image detection" if task == "IMAGE" else "Video detection"
    st.markdown(
        f'<div class="section-title">{task_title} evaluation</div>',
        unsafe_allow_html=True,
    )
    if not evaluations:
        st.info(
            f"No traceable {task_title.lower()} evaluation data is available. "
            "Model confidence and user detection history are not evaluation metrics."
        )
        return

    import pandas as pd

    metric_fields = (
        ("◎", "Accuracy", "accuracy"),
        ("↗", "Precision", "precision"),
        ("↘", "Recall", "recall"),
        ("⌁", "F1 score", "f1_score"),
    )
    for index, (record, provenance) in enumerate(evaluations):
        evaluation_type = (
            "Metadata-declared independent test"
            if provenance["evaluation_type"] == "independent_test"
            else "Validation"
        )
        evaluation_date = record.get("evaluation_date")
        date_label = (
            str(evaluation_date)[:10]
            if evaluation_date
            else "Date not recorded"
        )
        heading = f"{record['model_name']} · {evaluation_type} · {date_label}"
        with st.expander(heading, expanded=index == 0):
            metric_columns = st.columns(4)
            for column, (icon, label, field) in zip(
                metric_columns,
                metric_fields,
            ):
                with column:
                    render_metric_card(
                        icon,
                        label,
                        f"{record[field] * 100:.2f}%",
                        f"{evaluation_type} · {record['model_name']}",
                    )

            count_label = "evaluated images" if task == "IMAGE" else "evaluated clips"
            st.caption(
                f"Sample count: {provenance['sample_count']} {count_label} · "
                f"Task: {task_title}"
            )
            st.markdown("**Evaluation provenance**")
            st.caption(
                f"Model/checkpoint: {record['model_name']} · "
                f"checkpoint SHA-256: {provenance['checkpoint_sha256']}"
            )
            st.caption(
                f"Dataset identifier (SHA-256): {provenance['dataset_sha256']} · "
                f"evaluation type: {evaluation_type} · "
                f"date: {date_label}"
            )
            st.caption("Label mapping: FAKE = 0 · REAL = 1")
            preprocessing = ", ".join(
                f"{key}={value}"
                for key, value in provenance["preprocessing"].items()
            )
            st.caption(f"Preprocessing: {preprocessing}")
            evidence = provenance["source_group_evidence"]
            if provenance["source_group_disjoint"] and evidence:
                st.caption(
                    "Source groups: metadata declares disjoint; the supporting "
                    f"manifest reports 0 overlaps across "
                    f"{evidence['training_group_count']} training and "
                    f"{evidence['evaluation_group_count']} evaluation groups "
                    f"(SHA-256 {evidence['manifest_sha256']}). This interface "
                    "does not independently audit the manifest contents."
                )
            elif provenance["source_group_disjoint"]:
                st.caption(
                    "Source groups: declared disjoint in metadata, but supporting "
                    "evidence is missing; separation is not verified."
                )
            else:
                st.caption(
                    "Source groups: disjoint separation is not declared."
                )
            if is_valid_metric_value(record.get("roc_auc")):
                st.caption(f"ROC-AUC: {record['roc_auc'] * 100:.2f}%")

            class_metrics, confusion = st.columns(2)
            with class_metrics:
                st.markdown("**FAKE / REAL class-wise metrics**")
                if provenance["per_class_metrics"]:
                    rows = [
                        {
                            "Class": label,
                            "Precision": values["precision"],
                            "Recall": values["recall"],
                            "F1 score": values["f1_score"],
                            "Support": values["support"],
                        }
                        for label in ("FAKE", "REAL")
                        for values in (
                            provenance["per_class_metrics"].get(label),
                        )
                        if values is not None
                    ]
                    st.dataframe(
                        pd.DataFrame(rows),
                        width="stretch",
                        hide_index=True,
                        alt=(
                            f"Traceable {task_title.lower()} class-wise metrics "
                            "for FAKE and REAL samples"
                        ),
                    )
                else:
                    st.caption("No traceable class-wise metrics are available.")
            with confusion:
                st.markdown("**Confusion matrix counts**")
                matrix = provenance["confusion_matrix"]
                if matrix:
                    rows = [
                        {
                            "Actual label": label,
                            "Predicted FAKE": matrix[label]["FAKE"],
                            "Predicted REAL": matrix[label]["REAL"],
                        }
                        for label in ("FAKE", "REAL")
                    ]
                    st.dataframe(
                        pd.DataFrame(rows),
                        width="stretch",
                        hide_index=True,
                        alt=(
                            f"{task_title} confusion matrix with actual labels "
                            "in rows and predicted labels in columns"
                        ),
                    )
                else:
                    st.caption("No traceable confusion-matrix counts are available.")


def render_model_performance_page():
    render_page_heading(
        "Model performance",
        "Review evaluation results separately for images and video clips. "
        "Detection confidence and user activity are not evaluation metrics.",
        "MODEL EVALUATION",
    )
    metrics_error = None
    try:
        client = _authenticated_client()
        user_id = _current_user_id()
        metric_records = _load_metrics(client, user_id)["items"]
        models = _load_models(client, user_id)
    except ApiClientError as error:
        metric_records = []
        models = []
        metrics_error = str(error)

    traceable_metrics = []
    untraceable_count = 0
    for record in metric_records:
        provenance = parse_evaluation_provenance(record.get("evaluation_source"))
        if provenance is None or not has_valid_aggregate_metrics(record):
            untraceable_count += 1
            continue
        traceable_metrics.append((record, provenance))

    image_evaluations = [
        item for item in traceable_metrics if item[1]["task"] == "IMAGE"
    ]
    video_evaluations = [
        item for item in traceable_metrics if item[1]["task"] == "VIDEO"
    ]
    independent_test_by_task = {
        task: any(
            provenance["evaluation_type"] == "independent_test"
            and provenance["source_group_evidence"] is not None
            for _, provenance in evaluations
        )
        for task, evaluations in (
            ("IMAGE", image_evaluations),
            ("VIDEO", video_evaluations),
        )
    }

    if metrics_error:
        st.error(metrics_error)
    elif not metric_records:
        st.info("No evaluation metrics have been stored in the database.")
    if untraceable_count:
        st.warning(
            f"{untraceable_count} stored metric record(s) were omitted because "
            "task, preprocessing, label, or evaluation provenance is incomplete "
            "or inconsistent."
        )
    if not any(independent_test_by_task.values()):
        st.info(
            "Independent source-disjoint test results are not yet available. "
            "Current model performance should be interpreted as exploratory "
            "validation or diagnostic results."
        )
    else:
        for task, has_independent_test in independent_test_by_task.items():
            if not has_independent_test:
                task_title = "Image" if task == "IMAGE" else "Video"
                st.info(
                    f"{task_title} independent source-disjoint test results are "
                    "not yet available. Results for this pathway should be "
                    "interpreted as exploratory validation or diagnostic results."
                )
    st.caption(
        "Detection History contains user activity and is separate from model "
        "evaluation results."
    )

    _render_task_evaluation("IMAGE", image_evaluations)
    _render_task_evaluation("VIDEO", video_evaluations)

    st.markdown(
        '<div class="section-title">Deployed model paths</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Architecture references and checkpoint availability only; these cards "
        "are not evaluation results or model comparisons."
    )
    available_by_task = {model["task"]: model for model in models}
    image_model = available_by_task.get("IMAGE", {})
    video_model = available_by_task.get("VIDEO", {})
    image_status = (
        "Available"
        if image_model.get("available")
        else "Unavailable"
        if image_model
        else "Status not loaded"
    )
    video_status = (
        "Available"
        if video_model.get("available")
        else "Unavailable"
        if video_model
        else "Status not loaded"
    )
    image_card, video_card = st.columns(2)
    with image_card:
        st.markdown(
            f"""
            <div class="info-card">
              <div class="eyebrow">IMAGE ARCHITECTURE REFERENCE · {image_status.upper()}</div>
              <h3>MobileNetV2</h3>
              <p>Configured image inference path. Availability is a checkpoint-path
              check, not evidence of evaluation performance.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with video_card:
        st.markdown(
            f"""
            <div class="info-card">
              <div class="eyebrow">VIDEO ARCHITECTURE REFERENCE · {video_status.upper()}</div>
              <h3>Custom CNN</h3>
              <p>Sampled-frame video inference path. Its clip score variation is not
              a temporal metric.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.info(
        "Cross-model comparisons are withheld unless models share the same task, "
        "documented evaluation dataset, evaluation split, sample set, and label mapping."
    )
    render_footer()


def render_history_page():
    render_page_heading(
        "Detection history",
        "Search and review detection records stored by the backend.",
        "DATABASE CASE LOG",
    )
    search_col, type_col, result_col = st.columns([1.5, 1, 1])
    with search_col:
        search_text = st.text_input("Search filename", placeholder="Search by file name")
    with type_col:
        selected_type = st.selectbox("Media type", ["All types", "Image", "Video"])
    with result_col:
        selected_result = st.selectbox("Result", ["All results", "REAL", "FAKE"])
    with st.container():
        selected_status = st.selectbox(
            "Record status",
            ["All statuses", "Successful", "Failed"],
        )

    filter_signature = (
        search_text.strip(),
        selected_type,
        selected_result,
        selected_status,
    )
    if st.session_state.get("history_filter_signature") != filter_signature:
        st.session_state["history_filter_signature"] = filter_signature
        st.session_state["history_page"] = 1

    detection_type = {
        "All types": None,
        "Image": "IMAGE",
        "Video": "VIDEO",
    }[selected_type]
    predicted_class = None if selected_result == "All results" else selected_result
    status = {
        "All statuses": None,
        "Successful": "SUCCESS",
        "Failed": "FAILED",
    }[selected_status]
    page = st.session_state.get("history_page", 1)
    page_size = 20
    client = _authenticated_client()
    user_id = _current_user_id()

    try:
        history = _load_history_page(
            client,
            user_id,
            page,
            page_size,
            detection_type=detection_type,
            predicted_class=predicted_class,
            status=status,
            filename=search_text.strip() or None,
        )
    except ApiClientError as error:
        st.error(str(error))
        render_placeholder(
            "≡",
            "History unavailable",
            "Check that the backend is running, then retry this page.",
        )
        render_footer()
        return

    total = history["total"]
    total_pages = max(1, (total + page_size - 1) // page_size)
    if page > total_pages:
        page = total_pages
        history = _load_history_page(
            client,
            user_id,
            page,
            page_size,
            detection_type=detection_type,
            predicted_class=predicted_class,
            status=status,
            filename=search_text.strip() or None,
        )
        total = history["total"]
        total_pages = max(1, (total + page_size - 1) // page_size)
    st.session_state["history_page"] = page
    records = history["items"]

    if records:
        st.caption(f"{total} matching record(s) · Page {page} of {total_pages}")
        table_records = [
            {
                "ID": record["id"],
                "Filename": record["filename"],
                "Type": record["detection_type"],
                "Result": record["predicted_class"] or "—",
                "Model confidence": (
                    f"{record['prediction_score'] * 100:.2f}%"
                    if record["prediction_score"] is not None
                    else "—"
                ),
                "Model": record["model_name"],
                "Status": record["status"],
                "Processing time (s)": round(record["processing_time"], 2),
                "Created (UTC)": record["created_at"],
            }
            for record in records
        ]
        st.dataframe(
            table_records,
            width="stretch",
            hide_index=True,
            alt="Detection records matching the selected database filters",
        )
        st.caption(
            "Model confidence is the predicted-class score returned by the model; "
            "it is not a verified probability."
        )
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=table_records[0].keys())
        writer.writeheader()
        csv_records = [
            {
                **record,
                "Filename": _csv_safe_filename(record["Filename"]),
            }
            for record in table_records
        ]
        writer.writerows(csv_records)
        st.download_button(
            "Download this page as CSV",
            data=output.getvalue(),
            file_name="deepfake-detection-history.csv",
            mime="text/csv",
            key="download_history",
        )

        record_options = {
            f"#{record['id']} · {record['filename']} · {record['status']}": record["id"]
            for record in records
        }
        selected_record = st.selectbox(
            "Select a record to delete",
            ["Select a record", *record_options.keys()],
            key="history_delete_selection",
        )
        if st.button(
            "Delete selected record",
            disabled=selected_record == "Select a record",
            key="delete_history_record",
        ):
            try:
                client.delete_history_record(record_options[selected_record])
            except ApiClientError as error:
                st.error(str(error))
            else:
                _load_history_page.clear()
                _load_analysis_counts.clear()
                st.rerun()
    else:
        no_filters = (
            not search_text.strip()
            and selected_type == "All types"
            and selected_result == "All results"
            and selected_status == "All statuses"
        )
        title = (
            "No detection records yet"
            if total == 0 and no_filters
            else "No matching records"
        )
        description = (
            "Run an image or video analysis to add a real result to the database."
            if title == "No detection records yet"
            else "Try adjusting the filename search or filters."
        )
        render_placeholder("≡", title, description)

    navigation_columns = st.columns(3)
    with navigation_columns[0]:
        if st.button("Previous page", disabled=page <= 1, key="history_previous"):
            st.session_state["history_page"] = page - 1
            st.rerun()
    with navigation_columns[1]:
        st.caption(f"Page {page} of {total_pages}")
    with navigation_columns[2]:
        if st.button("Next page", disabled=page >= total_pages, key="history_next"):
            st.session_state["history_page"] = page + 1
            st.rerun()
    render_footer()


def render_about_page():
    render_page_heading(
        "About the project",
        "Project overview, current implementation, and clearly separated next steps.",
        "PROJECT PROFILE",
    )
    st.markdown(
        """
        <div class="info-card">
          <div class="eyebrow">ABSTRACT</div>
          <h3>Deepfake Image and Video Detection Using Deep Learning</h3>
          <p>This project explores deep-learning and computer-vision methods to classify
          image and video media as real or manipulated. The dashboard uses a configured
          MobileNetV2 checkpoint for image analysis and a local custom CNN with face detection
          and sampled-frame score aggregation for video.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-title">Project brief</div>', unsafe_allow_html=True)
    objectives, systems = st.columns(2)
    with objectives:
        st.markdown(
            """
            <div class="info-card">
              <div class="eyebrow">OBJECTIVES</div>
              <h3>What the project explores</h3>
              <p>Build image and video classification workflows; use face and frame analysis
              for video; and evaluate model behavior with standard classification metrics.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with systems:
        st.markdown(
            """
            <div class="info-card">
              <div class="eyebrow">SYSTEMS</div>
              <h3>Current &amp; planned</h3>
              <p><strong>Existing:</strong> MobileNetV2 image inference, a local custom-CNN
              video pathway, OpenCV face detection, sampled video analysis, FastAPI inference,
              and SQLite detection history.
              <strong>Planned:</strong> a frame-level video gallery, temporal model analysis,
              and reproducible comparisons on a source-disjoint test set.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Algorithms &amp; technology</div>', unsafe_allow_html=True)
    columns = st.columns(3)
    stack = [
        ("IMAGE", "MobileNetV2", "224 × 224 RGB input with MobileNetV2 preprocessing and a sigmoid model output."),
        ("VIDEO", "OpenCV + CNN", "Periodic frame sampling, Haar cascade face detection, score aggregation, and temporal signals."),
        ("TOOLKIT", "Python ecosystem", "TensorFlow/Keras, OpenCV, FastAPI, SQLAlchemy, SQLite, requests, and Streamlit."),
    ]
    for column, (eyebrow, title, description) in zip(columns, stack):
        with column:
            st.markdown(
                f'<div class="info-card"><div class="eyebrow">{eyebrow}</div>'
                f"<h3>{title}</h3><p>{description}</p></div>",
                unsafe_allow_html=True,
            )

    future, team = st.columns(2)
    with future:
        st.markdown(
            """
            <div class="info-card">
              <div class="eyebrow">FUTURE ENHANCEMENTS</div>
              <h3>Planned extensions</h3>
              <p>Evaluate both pathways on a comparable source-disjoint test set; add frame-level
              visual reports; develop temporal video analysis; and expand evaluation across datasets.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with team:
        st.markdown(
            """
            <div class="info-card">
              <div class="eyebrow">PROJECT TEAM</div>
              <h3>Team details</h3>
              <p>Team member names and project guide details were not present in the repository.
              Add the approved details here when available.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    render_footer()
