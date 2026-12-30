"""A small request limit, kept in memory. It suits one server process, which is how this app runs."""
import os
import threading
import time

from fastapi import HTTPException, Request


class Limiter:
    def __init__(self, texts_per_minute: int = 200):
        self.limit = texts_per_minute
        self.lock = threading.Lock()
        self.minute, self.used = 0, {}

    def check(self, request: Request, texts: int = 1) -> None:
        client = request.client.host if request.client else "unknown"
        if os.environ.get("RENDER"):  # behind Render's proxy, the visitor's address is in this header
            client = request.headers.get("cf-connecting-ip", client)
        minute = int(time.monotonic() // 60)
        with self.lock:
            if minute != self.minute:
                self.minute, self.used = minute, {}
            if self.used.get(client, 0) + texts > self.limit:
                raise HTTPException(429, "Too many requests. Try again in a minute.", {"Retry-After": "60"})
            self.used[client] = self.used.get(client, 0) + texts
