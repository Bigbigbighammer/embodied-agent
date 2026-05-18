#!/usr/bin/env python3
"""Test LLM API connectivity using .env configuration."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

api_key = os.environ.get("OPENAI_API_KEY", "")
base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
model = os.environ.get("LLM_MODEL", "gpt-5.2")

print(f"API Key: {api_key[:8]}...{api_key[-4:]}")
print(f"Base URL: {base_url}")
print(f"Model: {model}")
print("-" * 40)

from openai import OpenAI

client = OpenAI(api_key=api_key, base_url=base_url)

try:
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with only: OK"}],
        max_tokens=5,
        temperature=0.0,
        timeout=10.0,
    )
    reply = response.choices[0].message.content.strip()
    print(f"Response: {reply}")
    print("LLM connection: OK")
except Exception as e:
    print(f"LLM connection FAILED: {e}")
