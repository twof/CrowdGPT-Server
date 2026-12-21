"""Threads for heavy upload work, apart from the ones that answer requests."""
import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor


class UploadLane:
    def __init__(self, workers: int):
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="crowd-upload")

    async def run(self, fn, *args):
        """Heavy delta work (decompress, parse, store) — never on the request pool."""
        return await asyncio.get_running_loop().run_in_executor(self.executor, functools.partial(fn, *args))
