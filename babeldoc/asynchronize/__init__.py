import asyncio
import threading


class Args:
    def __init__(self, args, kwargs):
        self.args = args
        self.kwargs = kwargs


class AsyncCallback:
    def __init__(self):
        self.queue = asyncio.Queue()
        self.finished = False
        self.loop = asyncio.get_event_loop()
        self._finish_lock = threading.Lock()
        self._finish_scheduled = False

    def step_callback(self, *args, **kwargs):
        # Whenever a step is called, add to the queue but don't set finished to True, so __anext__ will continue
        args = Args(args, kwargs)

        # We have to use the threadsafe call so that it wakes up the event loop, in case it's sleeping:
        # https://stackoverflow.com/a/49912853/2148718
        self.loop.call_soon_threadsafe(self.queue.put_nowait, args)

    def finished_callback(self, *args, **kwargs):
        # Enqueue the terminal event and expose finished together on the event loop. Otherwise a
        # consumer can observe finished with an empty queue before the scheduled enqueue runs.
        with self._finish_lock:
            if self._finish_scheduled:
                return
            self._finish_scheduled = True
        terminal_args = Args(args, kwargs)
        self.loop.call_soon_threadsafe(self._enqueue_finish, terminal_args)

    def _enqueue_finish(self, args):
        self.queue.put_nowait(args)
        self.finished = True

    def __await__(self):
        # Since this implements __anext__, this can return itself
        return self.queue.get().__await__()

    def __aiter__(self):
        # Since this implements __anext__, this can return itself
        return self

    async def __anext__(self):
        # Keep waiting for the queue if a) we haven't finished, or b) if the queue is still full. This lets us finish
        # processing the remaining items even after we've finished
        if self.finished and self.queue.empty():
            raise StopAsyncIteration

        result = await self.queue.get()
        return result
