"""Mirror notebook progress and Optuna messages to an append-only text log."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
import logging
from pathlib import Path
import sys
import traceback


class _Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, text):
        self.console.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.console.flush()
        self.log.flush()


@contextmanager
def log_output(path):
    """Keep console output visible and save progress, warnings and failures."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", buffering=1) as log:
        # Optuna's existing console handler predates stdout/stderr redirection.
        logger = logging.getLogger("optuna")
        handler = logging.StreamHandler(log)
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(message)s"))
        logger.addHandler(handler)
        try:
            with redirect_stdout(_Tee(sys.stdout, log)), redirect_stderr(_Tee(sys.stderr, log)):
                print(f"\n=== CELL START {datetime.now().astimezone().isoformat()} ===")
                print(f"Full text log: {path.resolve()}")
                try:
                    yield
                except BaseException:
                    traceback.print_exc(file=log)
                    print("=== CELL STOPPED BEFORE COMPLETION ===")
                    raise
                else:
                    print("=== CELL COMPLETED ===")
        finally:
            logger.removeHandler(handler)
