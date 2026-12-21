from typing import Any, ClassVar, cast

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow


class GoogleOAuth:
    SCOPES: ClassVar[list[str]] = [
        "https://www.googleapis.com/auth/drive.readonly",
    ]

    CLIENT_FILENAME: ClassVar[str] = "google_oauth_client.json"
    TOKEN_FILENAME: ClassVar[str] = "google_drive_token.json"

    def __init__(self, config: Any) -> None:
        self.config = config
        self.credentials_dir = config.resolve_path("credentials")
        self.client_path = self.credentials_dir / self.CLIENT_FILENAME
        self.token_path = self.credentials_dir / self.TOKEN_FILENAME

    def authenticate(self) -> Credentials:
        if not self.client_path.is_file():
            raise FileNotFoundError(f"OAuth client file not found: {self.client_path}")

        credentials: Credentials | None = None

        if self.token_path.is_file():
            credentials = cast(
                Credentials,
                Credentials.from_authorized_user_file(
                    str(self.token_path),
                    self.SCOPES,
                ),
            )

        if credentials is not None and credentials.expired:
            if credentials.refresh_token:
                credentials.refresh(Request())
            else:
                credentials = None

        if credentials is None or not credentials.valid:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(self.client_path),
                self.SCOPES,
            )
            credentials = cast(
                Credentials,
                flow.run_local_server(
                    host="localhost",
                    port=0,
                    access_type="offline",
                    prompt="consent",
                ),
            )

        if credentials is None:
            raise RuntimeError("Google OAuth authentication failed.")

        self.credentials_dir.mkdir(parents=True, exist_ok=True)

        self.token_path.write_text(
            credentials.to_json(),
            encoding="utf-8",
        )

        return credentials
