import sds_agent
from sds_agent.config import Settings


def test_settings_load() -> None:
    assert sds_agent is not None
    settings = Settings()
    assert isinstance(settings, Settings)
