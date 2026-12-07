# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Sequence-width ladder: pad a micro-batch to a rung rather than always to the frame.

Both Neuron execution paths compile per shape, so the engine pads every jagged micro-batch to a
static width before the forward. One frame at `max_seq_len` keeps the graph count at one and pays
for every pad column; a ladder lets each micro-batch run at the narrowest rung that holds its
longest row, with a bounded number of compiled shapes. The arithmetic is unchanged: rows are
`[tokens | right pad]` under causal attention, so a real token never attends to a pad, and the
caller re-jags the outputs by row length.

Every rung must be a multiple of the width grid this build imposes (`seq_grid`). An empty ladder
keeps the single `max_seq_len` frame and skips every check, so bucketing off is a strict no-op.
"""

from bisect import bisect_left
from math import ceil, lcm, log2

#: Start the automatic ladder at 4096 tokens to limit compiled shapes per gradient mode.
SEQ_FLOOR = 4096

#: The Neuron flash kernels' sequence tile.
NEURON_SEQ_TILE = 512


def _grid_terms(config):
    """Return {constraint: factor} for every width constraint this engine configuration imposes."""
    terms = {"the Neuron flash sequence tile": NEURON_SEQ_TILE}
    if config.enable_sequence_parallel:
        terms["tensor_parallel_size (sequence parallel slice)"] = config.tensor_parallel_size
    terms["2 x tensor_parallel_size (parallelize_qwen3)"] = 2 * config.tensor_parallel_size
    if config.context_parallel_size > 1:
        sp = config.tensor_parallel_size if config.enable_sequence_parallel else 1
        terms["2 x context_parallel_size x sequence-parallel degree"] = 2 * config.context_parallel_size * sp
    return terms


def seq_grid(config):
    """Return the granularity every rung must be a multiple of: the lcm of the applicable terms."""
    return lcm(*_grid_terms(config).values())


def _auto_ladder(grid, maximum):
    """Powers of two from the floor up to `maximum`, snapped onto `grid`, with `maximum` on top."""
    floor = ceil(max(grid, SEQ_FLOOR) / grid) * grid
    if floor >= maximum:
        return (maximum,)
    widths = {maximum}
    for exponent in range(int(log2(floor)), ceil(log2(maximum))):
        widths.add(min(ceil(2**exponent / grid) * grid, maximum))
    return tuple(sorted(widths))


def resolve_seq_ladder(config, name="seq_buckets"):
    """Resolve `config.seq_buckets` into the ascending widths this engine pads to.

    `""` is one frame at `max_seq_len` and skips every check. `"auto"` derives power-of-two multiples
    of the grid from `max(grid, SEQ_FLOOR)` below `max_seq_len`. An explicit comma list is parsed,
    checked against the grid and `max_seq_len`, and sealed with `max_seq_len`.
    """
    raw, maximum = config.seq_buckets, config.max_seq_len
    if not str(raw).strip():
        return (maximum,)

    terms = _grid_terms(config)
    grid = lcm(*terms.values())
    if maximum % grid:
        described = ", ".join(f"{label}={factor}" for label, factor in terms.items())
        raise ValueError(
            f"{name}={raw!r} needs max_seq_len={maximum} to be a multiple of the sequence-width grid "
            f"{grid} (lcm of {described}); adjust the frame or clear {name}"
        )
    if str(raw).strip().lower() == "auto":
        return _auto_ladder(grid, maximum)

    rungs = sorted({int(entry) for entry in str(raw).replace(" ", "").strip("[]()").split(",") if entry})
    if any(rung <= 0 for rung in rungs):
        raise ValueError(f"{name}={raw!r}: every rung must be a positive integer")
    if any(rung > maximum for rung in rungs):
        raise ValueError(f"{name}={raw!r}: every rung must be at most max_seq_len={maximum}")
    if any(rung % grid for rung in rungs):
        raise ValueError(f"{name}={raw!r}: every rung must be a multiple of the grid {grid}")
    return tuple(sorted(set(rungs) | {maximum}))


def seq_width_for(ladder, longest, name="seq_buckets"):
    """Return the narrowest rung that holds a micro-batch whose longest row is `longest` tokens."""
    if longest > ladder[-1]:
        raise ValueError(
            f"{name}: a sample has {longest} tokens but the widest frame is max_seq_len={ladder[-1]}; "
            f"raise max_seq_len or truncate the data"
        )
    return ladder[bisect_left(ladder, longest)]
