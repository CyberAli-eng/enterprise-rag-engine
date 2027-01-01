"""Document text sent to the LLM must not reach the logs, whatever LOG_LEVEL is."""
import io
import logging

import httpx
import openai
import pytest

from app.config import get_settings
from app.core.logging_config import configure_logging

DOCUMENT_TEXT = "Acme pays 24 days of annual leave"


@pytest.fixture
def log_output(monkeypatch):
    """Apply the app's logging setup at a given level and return what it writes."""
    root, app_logger = logging.getLogger(), logging.getLogger("app")
    before = root.handlers[:], root.level, app_logger.level

    def configure(level: str) -> io.StringIO:
        output = io.StringIO()
        monkeypatch.setattr("sys.stdout", output)
        monkeypatch.setenv("LOG_LEVEL", level)
        get_settings.cache_clear()
        configure_logging()
        return output

    yield configure
    root.handlers[:] = before[0]
    root.setLevel(before[1])
    app_logger.setLevel(before[2])
    get_settings.cache_clear()


def _send_prompt() -> None:
    """One call with the real OpenAI client, answered locally with an error."""
    transport = httpx.MockTransport(lambda request: httpx.Response(400, json={"error": {"message": "no"}}))
    client = openai.OpenAI(api_key="test", base_url="http://llm.test/v1", max_retries=0,
                           http_client=httpx.Client(transport=transport))
    with pytest.raises(openai.BadRequestError):
        client.chat.completions.create(model="m", messages=[{"role": "user", "content": DOCUMENT_TEXT}])


@pytest.mark.parametrize("level", ["DEBUG", "INFO"])
def test_prompt_is_not_logged(log_output, level):
    output = log_output(level)
    _send_prompt()
    assert DOCUMENT_TEXT not in output.getvalue()


def test_debug_still_shows_the_apps_own_messages(log_output):
    output = log_output("DEBUG")
    logging.getLogger("app.services.example").debug("own detail")
    assert "own detail" in output.getvalue()


def test_warning_level_hides_info_messages(log_output):
    output = log_output("WARNING")
    logging.getLogger("app.services.example").info("own info")
    logging.getLogger("some.library").info("library info")
    assert output.getvalue() == ""
