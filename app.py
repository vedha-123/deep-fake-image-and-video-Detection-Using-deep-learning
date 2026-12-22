
import streamlit as st

from api_client.client import ApiClient, ApiClientError
from components.auth_pages import render_auth_page
from components.pages import (
    render_about_page,
    render_history_page,
    render_home_page,
    render_image_detection_page,
    render_model_performance_page,
    render_video_detection_page,
    clear_authenticated_caches,
)
from components.ui import inject_styles, render_sidebar_brand


AUTH_STATE_KEYS = (
    "authenticated_api_client",
    "authenticated_user",
    "auth_login_identifier",
    "auth_login_password",
    "auth_register_full_name",
    "auth_register_email",
    "auth_register_username",
    "auth_register_password",
    "auth_register_confirm_password",
    "auth_show_password",
    "auth_view",
    "auth_error",
    "auth_notice",
    "clear_login_password",
    "clear_registration_passwords",
    "project_navigation",
    "image_analysis",
    "video_analysis",
    "image_upload_version",
    "video_upload_version",
    "history_filter_signature",
    "history_page",
    "history_delete_selection",
)


PAGES = {
    "Home Dashboard": (":material/space_dashboard:", render_home_page),
    "Image Detection": (":material/image_search:", render_image_detection_page),
    "Video Detection": (":material/movie:", render_video_detection_page),
    "Model Performance": (":material/query_stats:", render_model_performance_page),
    "Detection History": (":material/history:", render_history_page),
    "About Project": (":material/info:", render_about_page),
}


def _clear_authentication_state() -> None:
    client = st.session_state.get("authenticated_api_client")
    if isinstance(client, ApiClient):
        client.close()
    clear_authenticated_caches()
    for key in tuple(st.session_state.keys()):
        if (
            key in AUTH_STATE_KEYS
            or key.startswith("image_upload_")
            or key.startswith("video_upload_")
        ):
            st.session_state.pop(key, None)


def _render_login_gate() -> bool:
    client = st.session_state.get("authenticated_api_client")
    if not isinstance(client, ApiClient):
        return False

    try:
        user = client.get_me()
    except ApiClientError as error:
        if error.status_code == 401:
            _clear_authentication_state()
            st.session_state["auth_notice"] = (
                "Your session has expired. Sign in again to continue."
            )
            return False
        st.error(str(error))
        st.stop()

    st.session_state["authenticated_user"] = user
    for key in (
        "auth_login_identifier",
        "auth_login_password",
        "auth_show_password",
        "auth_register_password",
        "auth_register_confirm_password",
        "clear_login_password",
        "clear_registration_passwords",
    ):
        st.session_state.pop(key, None)
    return True


def main():
    st.set_page_config(
        page_title="Deepfake Forensics",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()
    if not _render_login_gate():
        render_auth_page()
        return

    client = st.session_state["authenticated_api_client"]
    user = st.session_state["authenticated_user"]
    render_sidebar_brand()
    st.sidebar.markdown(
        '<p class="sidebar-section">Workspace</p>',
        unsafe_allow_html=True,
    )
    st.sidebar.caption("Signed in as")
    st.sidebar.text(user["full_name"])
    if st.sidebar.button(
        "Sign out",
        key="sign_out",
        icon=":material/logout:",
        width="stretch",
    ):
        try:
            client.logout()
        except ApiClientError as error:
            if error.status_code == 401:
                _clear_authentication_state()
                st.session_state["auth_notice"] = "You have been signed out."
                st.rerun()
            st.error(str(error))
            st.stop()
        _clear_authentication_state()
        st.session_state["auth_notice"] = "You have been signed out."
        st.rerun()

    st.sidebar.radio(
        "Project navigation",
        options=list(PAGES),
        format_func=lambda page: f"{PAGES[page][0]}   {page}",
        label_visibility="collapsed",
        key="project_navigation",
    )
    st.sidebar.markdown(
        """
        <div class="sidebar-status">
          <span class="status-dot"></span>
          <span>Local inference<br><small>Run on demand</small></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_page = st.session_state["project_navigation"]
    _, page_renderer = PAGES[selected_page]
    page_renderer()


if __name__ == "__main__":
    main()
