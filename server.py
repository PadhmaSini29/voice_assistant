"""
FastAPI WebSocket Server
========================
Handles one WebSocket client (the browser UI).

Messages sent TO client  (JSON):
  {"type": "state",      "data": "idle|listening|thinking|speaking"}
  {"type": "transcript", "data": "user said..."}
  {"type": "response",   "data": "assistant sentence..."}
  {"type": "word",       "data": {"word":"hello","start":0.1,"end":0.4}}
  {"type": "error",      "data": "error message"}

Messages received FROM client (JSON):
  {"type": "start"}         — begin a pipeline turn
  {"type": "interrupt"}     — stop TTS
  {"type": "clear"}         — clear conversation history
"""

import asyncio
import json
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import uvicorn

from pipeline import run_pipeline, interrupt, clear_history

app = FastAPI(title="Real-Time Voice Assistant")

# Serve the static frontend
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    async def send(msg: dict):
        try:
            await websocket.send_text(json.dumps(msg))
        except Exception:
            pass

    async def on_state(state: str):
        await send({"type": "state", "data": state})

    async def on_transcript(text: str):
        await send({"type": "transcript", "data": text})

    async def on_response(text: str):
        await send({"type": "response", "data": text})

    async def on_word(word: str, start: float, end: float):
        await send({"type": "word", "data": {"word": word, "start": start, "end": end}})

    pipeline_task = None

    try:
        async for raw in websocket.iter_text():
            try:
                msg = json.loads(raw)
            except Exception:
                continue

            t = msg.get("type")

            if t == "start":
                # Cancel previous if still running
                if pipeline_task and not pipeline_task.done():
                    interrupt()
                    try:
                        await asyncio.wait_for(pipeline_task, timeout=2)
                    except Exception:
                        pass

                pipeline_task = asyncio.create_task(
                    run_pipeline(
                        on_transcript = on_transcript,
                        on_response   = on_response,
                        on_word       = on_word,
                        on_state      = on_state,
                    )
                )

            elif t == "interrupt":
                interrupt()
                await send({"type": "state", "data": "idle"})

            elif t == "clear":
                clear_history()
                await send({"type": "state", "data": "idle"})

    except WebSocketDisconnect:
        interrupt()


if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
