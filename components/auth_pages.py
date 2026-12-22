import streamlit as st

from api_client.client import ApiClient, ApiClientError


def _render_auth_brand() -> None:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-mark">D</div>
          <div>
            <div class="brand-title">DEEPTRACE</div>
            <div class="brand-subtitle">AI media forensics</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _clear_hidden_form_state(view: str) -> None:
    if view == "login":
        keys = (
            "auth_register_full_name",
            "auth_register_email",
            "auth_register_username",
            "auth_register_password",
            "auth_register_confirm_password",
        )
    else:
        keys = (
            "auth_login_identifier",
            "auth_login_password",
            "auth_show_password",
        )
    for key in keys:
        st.session_state.pop(key, None)


def _render_login() -> None:
    st.markdown("### Sign in")
    st.caption("Use your username or email address to access your workspace.")
    if notice := st.session_state.pop("auth_notice", None):
        st.success(notice)
    if error := st.session_state.pop("auth_error", None):
        st.error(error)

    show_password = st.checkbox(
        "Show password",
        key="auth_show_password",
    )
    with st.form("login_form", clear_on_submit=False):
        identifier = st.text_input(
            "Username or email",
            key="auth_login_identifier",
            autocomplete="username",
        )
        password = st.text_input(
            "Password",
            type="default" if show_password else "password",
            key="auth_login_password",
            autocomplete="current-password",
        )
        submitted = st.form_submit_button(
            "Sign in",
            key="auth_login_submit",
            type="primary",
            width="stretch",
            icon=":material/login:",
        )

    if submitted:
        client = ApiClient()
        try:
            with st.spinner("Authenticating..."):
                client.login(identifier, password)
                user = client.get_me()
        except ApiClientError as error:
            client.close()
            st.session_state["auth_error"] = str(error)
            st.session_state["clear_login_password"] = True
            st.rerun()
        st.session_state["authenticated_api_client"] = client
        st.session_state["authenticated_user"] = user
        st.session_state["clear_login_password"] = True
        st.rerun()

    st.caption("New to DeepTrace?")
    if st.button(
        "Create an account",
        key="show_registration",
        icon=":material/person_add:",
    ):
        st.session_state["auth_view"] = "register"
        st.session_state.pop("auth_error", None)
        st.rerun()


def _render_registration() -> None:
    st.markdown("### Create your account")
    st.caption("Registration is open. Passwords are securely hashed by the API.")
    if error := st.session_state.pop("auth_error", None):
        st.error(error)

    with st.form("registration_form", clear_on_submit=False):
        full_name = st.text_input(
            "Full name",
            key="auth_register_full_name",
            autocomplete="name",
        )
        email = st.text_input(
            "Email address",
            type="email",
            key="auth_register_email",
            autocomplete="email",
        )
        username = st.text_input(
            "Username",
            key="auth_register_username",
            autocomplete="username",
        )
        password = st.text_input(
            "Password",
            type="password",
            key="auth_register_password",
            autocomplete="new-password",
        )
        confirm_password = st.text_input(
            "Confirm password",
            type="password",
            key="auth_register_confirm_password",
            autocomplete="new-password",
        )
        st.caption("Use 12–128 characters for your password.")
        submitted = st.form_submit_button(
            "Create account",
            key="auth_register_submit",
            type="primary",
            width="stretch",
            icon=":material/person_add:",
        )

    if submitted:
        if password != confirm_password:
            st.session_state["auth_error"] = "The passwords do not match."
            st.session_state["clear_registration_passwords"] = True
            st.rerun()

        client = ApiClient()
        try:
            with st.spinner("Creating your account..."):
                client.register(
                    full_name=full_name,
                    email=email,
                    username=username,
                    password=password,
                )
        except ApiClientError as error:
            client.close()
            st.session_state["auth_error"] = str(error)
            st.session_state["clear_registration_passwords"] = True
            st.rerun()
        client.close()
        st.session_state["auth_view"] = "login"
        st.session_state["auth_notice"] = (
            "Your account has been created. Sign in to continue."
        )
        st.session_state["clear_registration_passwords"] = True
        st.rerun()

    if st.button(
        "Back to sign in",
        key="show_login",
        icon=":material/arrow_back:",
    ):
        st.session_state["auth_view"] = "login"
        st.session_state.pop("auth_error", None)
        st.rerun()


def render_auth_page() -> None:
    st.space("large")
    left, center, right = st.columns([1, 1.15, 1])
    with center:
        with st.container(border=True):
            _render_auth_brand()
            st.markdown("## Deepfake image & video detection")
            st.caption("Secure access to your media forensics workspace.")
            view = st.session_state.get("auth_view", "login")
            _clear_hidden_form_state(view)
            if st.session_state.pop("clear_login_password", False):
                st.session_state.pop("auth_login_password", None)
            if st.session_state.pop("clear_registration_passwords", False):
                st.session_state.pop("auth_register_password", None)
                st.session_state.pop("auth_register_confirm_password", None)

            if view == "register":
                _render_registration()
            else:
                _render_login()
