import asyncio
import chainlit as cl
from chainlit.input_widget import Select
from src.config import TASKS
from src.tasks import get_task  # your dict: name -> task instance

import time
from src.tasks.autocomplete import finish

MAX_TURNS = 3  # last 3 messages, keeps local 4b models inside their context
# $env:PYTHONPATH="."; uv run chainlit run src/chainlit/app.py

@cl.on_chat_start
async def on_start():
    settings = await cl.ChatSettings([
        Select(id="style", label="Style", values=["formal", "fiction"], initial_index=1),    # formal, fiction
        Select(id="task", label="Task", values=list(TASKS), initial_index=4),       # Test, Grammar, Q&A, Feedback, Autocorrect
    ]).send()
    cl.user_session.set("settings", settings)
    cl.user_session.set("history", [])

@cl.on_settings_update
async def on_update(settings):
    cl.user_session.set("settings", settings)

@cl.on_message
async def main(message: cl.Message):
    s = cl.user_session.get("settings")
    history = cl.user_session.get("history")
    task = get_task(s["task"], style=s["style"])

    if s["task"] == "autocomplete":
        # Logs prompt sent to Ollama. Click on expand prompt to see everything sent to Ollama
        prompt = task.build_prompt(message.content)
        async with cl.Step(name="prompt", type="tool") as step:
            step.output = f"```text\n{prompt}\n```\nlast 40 chars: `{prompt[-40:]!r}`"

        msg = cl.Message(content="")
        # print("message: ", msg)
        start, ttft, raw = time.perf_counter(), None, ""
        async for tok in task.stream(message.content):
            if ttft is None:
                ttft = time.perf_counter() - start
            raw += tok
            await msg.stream_token(tok)
        done = finish(raw, task.last_done_reason)
        # print("finish:", done)
        await msg.stream_token(
            f"\n\n---\nfinished: `{done}`\nstop: {task.last_done_reason} | "
            f"TTFT {ttft or 0:.2f}s | total {time.perf_counter() - start:.2f}s")
        await msg.send()
        return


    response = await asyncio.to_thread(
        task.run, message.content, style=s["style"], history=history[-MAX_TURNS:]
    )

    history.append({"role": "user", "task": s["task"], "content": message.content})
    history.append({"role": "assistant", "task": s["task"], "content": response})
    await cl.Message(content=response).send()