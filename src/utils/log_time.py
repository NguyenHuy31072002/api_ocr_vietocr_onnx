import time

class LogTime:
    start_time = None
    end_time = None
    diff_time = None

    def __init__(self):
        self.start_time = time.time()

    def end(self, title):
        self.end_time = time.time()
        self.diff_time = self.end_time - self.start_time
        print(f"{title}: {self.diff_time:.2f} seconds")
