"""Graceful stop wrapper for ``levanter.main.train_lm`` on time-limited TPU VMs."""

from __future__ import annotations

import argparse
import functools
import logging
import signal
import sys
import threading
import time
from typing import Sequence

logger = logging.getLogger(__name__)


def wrap_training_steps(
    orig_training_steps,
    stop_event: threading.Event,
    *,
    stop_after_step: int | None = None,
    deadline_epoch: float | None = None,
    clock=time.time,
):
    """Wrap ``Trainer.training_steps`` to break cleanly after a completed step on limit/signal."""

    @functools.wraps(orig_training_steps)
    def _wrapped(self, state, train_loader):
        for info in orig_training_steps(self, state, train_loader):
            yield info
            next_state_step = int(info.state.step)
            if stop_after_step is not None and next_state_step >= stop_after_step:
                logger.info(
                    "[session] Reached chunk target state.step=%d (>= %d); finishing cleanly.",
                    next_state_step,
                    stop_after_step,
                )
                break
            if stop_event.is_set():
                logger.info(
                    "[session] Stop signal received after step=%d; saving final checkpoint and exiting.",
                    int(info.step),
                )
                break
            if deadline_epoch is not None and clock() >= deadline_epoch:
                logger.info(
                    "[session] Wallclock deadline reached after step=%d; saving final checkpoint and exiting.",
                    int(info.step),
                )
                break

    return _wrapped


def parse_session_args(argv: Sequence[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    """Extract session-control flags while preserving all Levanter CLI flags verbatim."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--stop-after-step", type=int, default=None)
    parser.add_argument("--deadline-epoch", type=float, default=None)
    return parser.parse_known_args(list(argv) if argv is not None else sys.argv[1:])


def main(argv: Sequence[str] | None = None) -> None:
    """Launch ``levanter.main.train_lm`` with graceful SIGTERM/deadline/step-cap exit."""
    args, levanter_args = parse_session_args(argv)
    stop_event = threading.Event()

    def _on_signal(signum: int, _frame: object) -> None:
        logger.warning("[session] Caught signal %d; will finish current step cleanly.", signum)
        stop_event.set()

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    import levanter
    from levanter.main import train_lm
    from levanter.trainer import Trainer

    orig_training_steps = Trainer.training_steps
    Trainer.training_steps = wrap_training_steps(
        orig_training_steps,
        stop_event,
        stop_after_step=args.stop_after_step,
        deadline_epoch=args.deadline_epoch,
    )
    try:
        levanter.config.main(train_lm.main, args=levanter_args)()
    finally:
        Trainer.training_steps = orig_training_steps
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)


if __name__ == "__main__":
    main()
