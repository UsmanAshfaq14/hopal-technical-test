"""List the models each LLM provider makes available with your key.

Usage (from any folder):  .\\.venv\\Scripts\\python.exe scripts\\check_llm_access.py
The key is read from .env and is never printed.
"""
import os
import sys
from pathlib import Path

# Make `src` importable even when the script is run from another folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402
from openai import OpenAI  # noqa: E402

from src.llm_config import PROVIDERS  # noqa: E402


def main():
    load_dotenv(PROJECT_ROOT / ".env")
    for name, cfg in PROVIDERS.items():
        print(f"=== {name} ===")
        api_key = os.getenv(cfg["api_key_env"])
        if not api_key:
            print(f"key not set ({cfg['api_key_env']} missing in .env)")
            continue
        try:
            client = OpenAI(base_url=cfg["base_url"], api_key=api_key)
            for model_id in sorted(m.id for m in client.models.list()):
                print(model_id)
        except Exception as exc:  # one provider failing must not stop the other
            # Some APIs echo the key in error messages: mask it before printing.
            message = str(exc).replace(api_key, "***")
            print(f"error: {type(exc).__name__}: {message}")


if __name__ == "__main__":
    main()
