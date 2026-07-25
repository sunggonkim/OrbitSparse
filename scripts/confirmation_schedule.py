#!/usr/bin/env python3
"""Construct deterministic, fully-crossed confirmation schedules.

The schedule is deliberately separate from a runner.  A runner can add
telemetry and execute commands, but it must not be able to silently collapse
an independent circuit instance, active-ID layout, system replicate, or
thermal block into a cosmetic ``seed`` label.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any, Iterable


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _identifier(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _axis(values: Iterable[object], *, label: str) -> list[int]:
    result = list(values)
    if (
        not result
        or any(isinstance(value, bool) or not isinstance(value, int)
               or value < 0 for value in result)
        or len(set(result)) != len(result)
    ):
        raise ValueError(f"{label} must contain unique non-negative integers")
    return result


def _cells(values: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    cells = list(values)
    identifiers = [_identifier(cell.get("id"), label="cell id")
                   for cell in cells if isinstance(cell, dict)]
    if len(identifiers) != len(cells) or len(set(identifiers)) != len(cells):
        raise ValueError("cells must have unique non-empty ids")
    return cells


def build_schedule(
    *,
    instance_seeds: Iterable[object],
    layout_seeds: Iterable[object],
    system_replicates: Iterable[object],
    thermal_blocks: Iterable[object],
    cells: Iterable[dict[str, Any]],
    variants: Iterable[object],
    campaign_seed: int,
) -> list[dict[str, Any]]:
    """Return an order-randomized, fully-crossed backend-paired schedule.

    Every unique ``(instance_seed, layout_seed, system_replicate, cell)`` is
    emitted in every thermal block and for every requested variant.  ``pair_id``
    identifies the identical workload/system context that variants must be
    paired within; it intentionally excludes ``variant`` and run order.
    """

    if isinstance(campaign_seed, bool) or not isinstance(campaign_seed, int):
        raise ValueError("campaign_seed must be an integer")
    instances = _axis(instance_seeds, label="instance_seeds")
    layouts = _axis(layout_seeds, label="layout_seeds")
    replicates = _axis(system_replicates, label="system_replicates")
    blocks = _axis(thermal_blocks, label="thermal_blocks")
    selected_cells = _cells(cells)
    selected_variants = [_identifier(value, label="variant") for value in variants]
    if len(set(selected_variants)) != len(selected_variants):
        raise ValueError("variants must be unique")

    per_block: dict[int, list[dict[str, Any]]] = {block: [] for block in blocks}
    for thermal_block in blocks:
        for instance_seed in instances:
            for layout_seed in layouts:
                for system_replicate in replicates:
                    for cell in selected_cells:
                        pair_context = {
                            "instance_seed": instance_seed,
                            "layout_seed": layout_seed,
                            "system_replicate": system_replicate,
                            "thermal_block": thermal_block,
                            "cell_id": cell["id"],
                        }
                        pair_id = hashlib.sha256(
                            _canonical_bytes(pair_context)
                        ).hexdigest()[:24]
                        for variant in selected_variants:
                            identity = {**pair_context, "variant": variant}
                            per_block[thermal_block].append({
                                **identity,
                                "pair_id": pair_id,
                                "task_id": hashlib.sha256(
                                    _canonical_bytes(identity)
                                ).hexdigest()[:24],
                            })

    schedule: list[dict[str, Any]] = []
    global_order = 0
    for thermal_block in blocks:
        tasks = per_block[thermal_block]
        # A distinct derived PRNG stream prevents the ordering of an early
        # thermal block from determining later blocks.
        random.Random(campaign_seed ^ (thermal_block << 17)).shuffle(tasks)
        for block_order, task in enumerate(tasks):
            schedule.append({
                **task,
                "global_randomized_order": global_order,
                "thermal_block_randomized_order": block_order,
            })
            global_order += 1
    if len({task["task_id"] for task in schedule}) != len(schedule):
        raise ValueError("schedule task identifiers are not unique")
    return schedule


__all__ = ["build_schedule"]
