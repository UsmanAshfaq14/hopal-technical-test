"""LLM provider settings.

Both providers expose an OpenAI-compatible API, so a single client library
(`openai`) works for both: only the base URL and the key change.
Model IDs are added in M3, once chosen with scripts/check_llm_access.py.
"""

PROVIDERS = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key_env": "GEMINI_API_KEY",  # name of the variable in .env, not the key itself
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
    },
}
