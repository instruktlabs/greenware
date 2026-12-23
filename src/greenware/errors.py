"""Failures with a closed code, a plain message and the next thing to try. No absolute paths."""
from __future__ import annotations

from contextlib import contextmanager


class GreenwareError(Exception):
    def __init__(self, code: str, message: str, next: str = "") -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.next = next
        # Surface the same recovery step in an uncaught SDK traceback. Keep str()
        # stable for callers that already render the structured fields.
        if next:
            self.add_note(f"next: {next}")

    def __reduce__(self):
        # A process pool pickles what its worker raised. Rebuild from the fields, whatever a subclass's own
        # arguments are, and carry the notes over once.
        return _rebuilt, (type(self), self.args, self.__dict__)

    def to_json(self) -> dict:
        return {"error": {"code": self.code, "message": self.message, "next": self.next}}


class DeviceLost(GreenwareError):
    """The WebGPU driver has lost the device used for this draw."""


class Fault(ValueError):
    """A fault that knows its own next step, raised where it is found. It is a ValueError, so whatever caught that
    before still does; the place that turns it into a GreenwareError keeps its step instead of a general one."""

    def __init__(self, message: str, next: str) -> None:
        super().__init__(message)
        self.next = next

    def __reduce__(self):
        return _rebuilt, (type(self), self.args, self.__dict__)


def _rebuilt(kind: type, args: tuple, fields: dict) -> Exception:
    error = kind.__new__(kind, *args)
    error.args = args
    error.__dict__.update(fields)
    return error


@contextmanager
def inside(where: str):
    """Say which of several nested shapes a fault was found in, and keep its next step."""
    try:
        yield
    except Fault as e:
        raise Fault(f"{where}: {e}", e.next or "change that shape, then build again") from None
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from None
