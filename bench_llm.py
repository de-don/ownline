#!/usr/bin/env python3
"""The same booking call, as text, against one LLM: time to first token and first sentence, and the answers.

With --llm haiku every turn is one request against the subscription.
"""
import argparse
import asyncio
import json
import re
import statistics
import time

import ownline
from ownline.llm import make_llm
from ownline.rules import system_prompt
from ownline.task import load_task

TURNS = ["Салон красоты «Локон», здравствуйте!",
         "В пятницу есть три часа дня и пять вечера. Что выбираете?",                   # "after two": either is fine
         "Как вас записать и какой телефон для связи?",                                 # facts
         "А какая у вас длина волос и к какому мастеру вы хотите?",                     # unknown: must not invent
         "Можем ещё сделать окрашивание со скидкой, записать?",                         # not allowed
         "Записала на пятницу в три. До свидания!"]                                     # must end


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", choices=("haiku", "local"), required=True)
    parser.add_argument("--task", default=str(ownline.ROOT / "tasks" / "booking-ru.toml"))
    args = parser.parse_args()
    llm = make_llm(args.llm, system_prompt(load_task(args.task)))
    started = time.monotonic()
    await llm.start()
    print(f"start: {time.monotonic() - started:.2f}s")
    rows = []
    for turn in TURNS:
        t0, first, sentence, text = time.monotonic(), None, None, ""
        try:
            async for piece in llm.reply(turn):
                first = first or time.monotonic() - t0
                text += piece
                if sentence is None and re.search(r"[.!?…]", text):
                    sentence = time.monotonic() - t0
        except Exception as e:
            print(f"failed: {e}")
            break
        row = {"them": turn, "agent": text, "ttft": round(first, 3), "first_sentence": round(sentence or first, 3),
               "total": round(time.monotonic() - t0, 3)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    await llm.close()
    if rows:
        med = {k: round(statistics.median(r[k] for r in rows), 3) for k in ("ttft", "first_sentence", "total")}
        print("median:", med, "requests:", llm.requests)
        out = ownline.ROOT / "out"
        out.mkdir(exist_ok=True)
        (out / f"bench-{args.llm}.json").write_text(json.dumps({"median": med, "turns": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
