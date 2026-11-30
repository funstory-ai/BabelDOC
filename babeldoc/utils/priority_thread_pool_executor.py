from concurrent.futures import ThreadPoolExecutor


class PriorityThreadPoolExecutor(ThreadPoolExecutor):
    def submit(self, fn, *args, **kwargs):
        kwargs.pop("priority", None)
        return super().submit(fn, *args, **kwargs)
