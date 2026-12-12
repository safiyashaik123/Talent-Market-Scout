"""Small, explicit exception types so failures can be explained to the user."""


class ConfigError(Exception):
    """A required setting (API key, etc.) is missing."""


class LLMQuotaError(Exception):
    """The LLM provider rejected the call because of rate limits or quota."""


class LLMOutputError(Exception):
    """The LLM kept returning malformed or empty structured output."""
