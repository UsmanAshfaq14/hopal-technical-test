# Both providers have an OpenAI-compatible API, so the openai client works for both.
# "mock" answers from canned replies without network (used by scripts/self_test.py).

PROVIDERS = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key_env": "GEMINI_API_KEY",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
    },
    "mock": {"base_url": None, "api_key_env": None},
}

# Gemini: newest flash model that answered reliably on the free tier. 3.8 and 3.7 failed
# 2 of 4 test calls each (timeouts and 503 errors, 74-89 s when they did answer).
MODELS = {
    "Gemini 3.6 Flash": {"provider": "gemini", "model_id": "gemini-3.6-flash",
                         "family": "Google Gemini", "size": "not disclosed"},
    "gpt-oss-120b": {"provider": "groq", "model_id": "openai/gpt-oss-120b",
                     "family": "OpenAI gpt-oss", "size": "117B total, 5.1B active (MoE)"},
    "gpt-oss-20b": {"provider": "groq", "model_id": "openai/gpt-oss-20b",
                    "family": "OpenAI gpt-oss", "size": "21B total, 3.6B active (MoE)"},
    "Qwen3.8-27B": {"provider": "groq", "model_id": "qwen/qwen3.8-27b",
                    "family": "Alibaba Qwen", "size": "27B"},
    "mock": {"provider": "mock", "model_id": "mock", "family": "test", "size": "-"},
}
CORE_MODELS = ["Gemini 3.6 Flash", "gpt-oss-120b", "gpt-oss-20b", "Qwen3.8-27B"]

# same settings for every model; reasoning effort stays at the provider default
TEMPERATURE = 1.0
MAX_TOKENS = 16000
MAX_FIX_ITERATIONS = 5  # the article's threshold for critical errors

API_TIMEOUT_S = 180
API_MAX_RETRIES = 5
API_RETRY_WAIT_S = 30
