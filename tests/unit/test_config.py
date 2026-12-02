"""Settings, loaded the way the README tells a reader to load them.

The README says ``cp .env.example .env``, so that is what these tests do — with the real file,
copied, never a hand-written stand-in. A test that wrote its own dotenv would have passed
throughout the bug this file exists to prevent: ``.env.example`` lists every optional variable
with an empty value, and an empty value is not the same thing as an absent one.
"""

import shutil
from pathlib import Path

import pytest

from sds_agent.config import PROVIDER_KEY_NAMES, Settings
from sds_agent.llm.providers import NO_KEY_PROVIDERS, LLMConfigurationError, check_configuration

ENV_EXAMPLE = Path(".env.example")

BLANK_IN_EXAMPLE = (
    "LLM_MODEL",
    "LLM_FALLBACK_PROVIDER",
    "LLM_FALLBACK_MODEL",
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
)
"""Every variable ``.env.example`` leaves empty. Each one is checked below."""


@pytest.fixture
def from_example(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Settings loaded from a copy of the real ``.env.example``, as the README prescribes.

    The environment is cleared of the same variables first: a key exported in the shell this
    test runs in would otherwise mask exactly the case being checked.
    """
    monkeypatch.chdir(tmp_path)
    shutil.copy(Path(__file__).parents[2] / ENV_EXAMPLE, tmp_path / ".env")
    for name in BLANK_IN_EXAMPLE:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    return Settings()


def test_the_example_file_still_leaves_those_variables_empty() -> None:
    """The fixture's premise, checked against the file rather than assumed.

    If someone fills one of these in, the test below stops proving anything, so the premise is
    asserted here instead of silently weakening.
    """
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    for name in BLANK_IN_EXAMPLE:
        assert f"\n{name}=\n" in f"\n{text}\n", f"{name} is no longer empty in .env.example"


def test_settings_load_from_the_real_example_file(from_example: Settings) -> None:
    """``cp .env.example .env`` must not crash. This is the #43 regression test.

    Before the fix, ``LLM_FALLBACK_PROVIDER=`` was read as ``""``, which is not one of the
    allowed providers, so constructing ``Settings`` raised a ValidationError and nothing in
    the project could start.
    """
    assert from_example.LLM_PROVIDER == "template"
    assert from_example.LLM_FALLBACK_PROVIDER is None


@pytest.mark.parametrize("provider", sorted(PROVIDER_KEY_NAMES))
def test_an_empty_api_key_is_no_key(from_example: Settings, provider: str) -> None:
    """An empty key is an absent key, not a credential that happens to be empty.

    The distinction matters more than the crash did: a key read as present and empty is one
    the code would carry into a provider call, and the error would come back from the vendor
    instead of from the configuration.
    """
    assert getattr(from_example, PROVIDER_KEY_NAMES[provider]) is None
    assert from_example.api_key_for(provider) is None
    assert not from_example.api_key_for(provider)


def test_whitespace_is_not_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """A line left as ``GEMINI_API_KEY= `` is unset, not a key made of one space."""
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    assert Settings(_env_file=None).GEMINI_API_KEY is None


def test_a_real_key_is_kept_and_trimmed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Normalising blanks must not normalise away a key someone actually set."""
    monkeypatch.setenv("GEMINI_API_KEY", "  abc123  ")
    settings = Settings(_env_file=None)
    assert settings.GEMINI_API_KEY == "abc123"
    assert settings.api_key_for("gemini") == "abc123"


def test_a_blank_fallback_provider_means_no_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty, whitespace and absent all mean the same thing: do not configure a fallback."""
    for value in ("", "   "):
        monkeypatch.setenv("LLM_FALLBACK_PROVIDER", value)
        assert Settings(_env_file=None).LLM_FALLBACK_PROVIDER is None
    monkeypatch.delenv("LLM_FALLBACK_PROVIDER")
    assert Settings(_env_file=None).LLM_FALLBACK_PROVIDER is None


def test_a_real_fallback_provider_is_still_validated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only blankness is forgiven; a typo is still an error."""
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "gemmini")
    with pytest.raises(ValueError, match="LLM_FALLBACK_PROVIDER"):
        Settings(_env_file=None)


def test_the_example_file_gives_a_working_template_configuration(from_example: Settings) -> None:
    """Template mode must work from the example file with no key at all.

    ``check_configuration`` is what the graph calls before it builds anything, so a run
    started straight after ``cp .env.example .env`` has to get past it.
    """
    assert from_example.LLM_PROVIDER in NO_KEY_PROVIDERS
    check_configuration(from_example)


def test_a_hosted_provider_without_a_key_still_fails_clearly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Treating a blank key as unset must not turn a missing key into a silent downgrade."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "some-model-1")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    with pytest.raises(LLMConfigurationError, match="GEMINI_API_KEY is not set"):
        check_configuration(Settings(_env_file=None))
