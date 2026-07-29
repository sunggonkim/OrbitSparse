#!/usr/bin/env python3
"""Construct deterministic, fully-crossed confirmation schedules.

The schedule is deliberately separate from a runner.  A runner can add
telemetry and execute commands, but it must not be able to silently collapse
an independent circuit instance, active-ID layout, system replicate, or
thermal block into a cosmetic ``seed`` label.
"""

from __future__ import annotations

import hashlib
import itertools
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
    balanced_contiguous_variants: bool = False,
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
    per_block_pairs: dict[int, list[dict[str, Any]]] = {
        block: [] for block in blocks
    }
    family_pairs: dict[str, list[dict[str, Any]]] = {
        str(cell["id"]): [] for cell in selected_cells
    }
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
                        pair_tasks: dict[str, dict[str, Any]] = {}
                        for variant in selected_variants:
                            identity = {**pair_context, "variant": variant}
                            task = {
                                **identity,
                                "pair_id": pair_id,
                                "task_id": hashlib.sha256(
                                    _canonical_bytes(identity)
                                ).hexdigest()[:24],
                            }
                            per_block[thermal_block].append(task)
                            pair_tasks[variant] = task
                        pair = {
                            "pair_id": pair_id,
                            "cell_id": str(cell["id"]),
                            "tasks": pair_tasks,
                        }
                        per_block_pairs[thermal_block].append(pair)
                        family_pairs[str(cell["id"])].append(pair)

    schedule: list[dict[str, Any]] = []
    global_order = 0
    if balanced_contiguous_variants:
        if len(selected_variants) != 3:
            raise ValueError(
                "balanced contiguous scheduling requires exactly 3 variants"
            )
        permutations = list(itertools.permutations(selected_variants))
        for family_index, family_id in enumerate(sorted(family_pairs)):
            pairs = list(family_pairs[family_id])
            family_seed = int.from_bytes(
                hashlib.sha256(
                    _canonical_bytes(
                        {
                            "campaign_seed": campaign_seed,
                            "family": family_id,
                            "purpose": "balanced-arm-permutations-v1",
                        }
                    )
                ).digest()[:8],
                byteorder="big",
                signed=False,
            )
            random.Random(family_seed).shuffle(pairs)
            for pair_index, pair in enumerate(pairs):
                permutation = permutations[
                    (pair_index + family_index) % len(permutations)
                ]
                pair["variant_permutation"] = list(permutation)
        for thermal_block in blocks:
            pairs = per_block_pairs[thermal_block]
            random.Random(
                campaign_seed ^ (thermal_block << 17)
            ).shuffle(pairs)
            block_order = 0
            for pair in pairs:
                permutation = pair.get("variant_permutation")
                if not isinstance(permutation, list):
                    raise AssertionError(
                        "pair variant permutation was not assigned"
                    )
                for pair_position, variant in enumerate(permutation):
                    task = pair["tasks"][variant]
                    schedule.append({
                        **task,
                        "pair_variant_permutation": permutation,
                        "pair_variant_position": pair_position,
                        "global_randomized_order": global_order,
                        "thermal_block_randomized_order": block_order,
                    })
                    global_order += 1
                    block_order += 1
    else:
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
