"""
LLM Agent — Streaming Groq (llama-3.3-70b-versatile)
Returns full response in one call or streams sentence-by-sentence
for lowest TTS latency.
"""

import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SYSTEM_PROMPT = (
    "You are a friendly, concise AI voice assistant. "
    "Keep responses short (1-3 sentences) and natural-sounding for speech. "
    "Do not use bullet points, markdown, or special characters."
)


def chat(text: str, history: list = None) -> str:
    """
    Non-streaming: returns the full response as a string.
    history = [{"role": "user"/"assistant", "content": "..."}]
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": text})

    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        max_tokens=256,
        temperature=0.7,
    )
    return resp.choices[0].message.content.strip()


def chat_stream(text: str, history: list = None):
    """
    Generator that yields sentence fragments as they arrive from the LLM.
    Each yielded value is a sentence string ready to be sent to TTS.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": text})

    stream = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        max_tokens=256,
        temperature=0.7,
        stream=True,
    )

    buffer = ""
    DELIMITERS = ".!?,"

    for chunk in stream:
        delta = chunk.choices[0].delta.content or ""
        buffer += delta
        # Yield complete sentences as soon as we have them
        while True:
            cut = -1
            for i, ch in enumerate(buffer):
                if ch in DELIMITERS and i + 1 < len(buffer):
                    cut = i + 1
                    break
            if cut == -1:
                break
            sentence = buffer[:cut].strip()
            buffer   = buffer[cut:]
            if sentence:
                yield sentence

    # Yield any remaining text
    if buffer.strip():
        yield buffer.strip()
