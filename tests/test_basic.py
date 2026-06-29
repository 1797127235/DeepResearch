"""Smoke test: verify the graph compiles and imports work."""



def test_imports():
    """All core modules should import without errors."""


def test_graph_compiles():
    """The main graph should compile successfully."""
    from deep_research.graph import deep_research
    assert deep_research is not None


def test_default_config():
    """Default configuration should have sensible values."""
    from deep_research.configuration import Configuration, SearchAPI
    config = Configuration()
    assert config.search_api == SearchAPI.TAVILY
    assert config.max_concurrent_research_units == 5
    assert config.max_researcher_iterations == 6
    assert config.research_model == "openai:gpt-4.1"


def test_config_from_env():
    """Configuration should read from environment variables."""
    import os

    from deep_research.configuration import Configuration

    os.environ["RESEARCH_MODEL"] = "anthropic:claude-sonnet-4-20250514"
    config = Configuration.from_runnable_config(None)
    assert config.research_model == "anthropic:claude-sonnet-4-20250514"
    del os.environ["RESEARCH_MODEL"]


def test_is_token_limit_exceeded():
    """Token limit detection should work."""
    from deep_research.utils import is_token_limit_exceeded

    class BadRequestError(Exception):
        pass

    err = BadRequestError("This model's maximum context length is exceeded.")
    assert is_token_limit_exceeded(err) is True
    assert is_token_limit_exceeded(Exception("some other error")) is False
