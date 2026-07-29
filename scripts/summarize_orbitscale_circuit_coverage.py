#!/usr/bin/env python3
"""Revalidate a sealed coverage campaign and emit JSON/TeX summaries."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import run_orbitscale_circuit_coverage as runner


SUMMARY_VERSION = "orbitscale-real-circuit-coverage-summary-v2"


class SummaryError(ValueError):
    """Raised when a manifest, input, artifact, or evidence row is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SummaryError(message)


def _load_json(path: Path) -> Any:
    try:
        return runner._load_json_bytes(path.read_bytes(), str(path))
    except runner.CoverageError as error:
        raise SummaryError(str(error)) from error


def _verify_external_record(record: Mapping[str, object]) -> Path:
    _require(record.get("scope") == "external", "expected external file record")
    path = Path(str(record.get("path"))).resolve(strict=True)
    kind = record.get("kind")
    _require(isinstance(kind, str) and kind, "external file kind is invalid")
    try:
        observed = runner.external_file_record(path, kind)
    except runner.CoverageError as error:
        raise SummaryError(str(error)) from error
    _require(observed == record, f"external file digest mismatch: {path}")
    return path


def _verify_artifact_record(
    record: Mapping[str, object], root: Path
) -> Path:
    _require(record.get("scope") == "artifact", "expected artifact file record")
    encoded_path = record.get("path")
    kind = record.get("kind")
    _require(
        isinstance(encoded_path, str) and encoded_path,
        "artifact path is invalid",
    )
    _require(isinstance(kind, str) and kind, "artifact file kind is invalid")
    path = (root / encoded_path).resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError as error:
        raise SummaryError(f"artifact path escapes campaign: {path}") from error
    try:
        observed = runner.artifact_file_record(path, root, kind)
    except runner.CoverageError as error:
        raise SummaryError(str(error)) from error
    _require(observed == record, f"artifact digest mismatch: {encoded_path}")
    return path


def _parse_command(command: object) -> tuple[str, dict[str, str]]:
    _require(
        isinstance(command, list)
        and len(command) >= 3
        and len(command) % 2 == 1
        and all(isinstance(value, str) for value in command),
        "evidence command must be a binary followed by option/value pairs",
    )
    options: dict[str, str] = {}
    for index in range(1, len(command), 2):
        option = command[index]
        value = command[index + 1]
        _require(option.startswith("--"), f"invalid command option: {option}")
        _require(option not in options, f"duplicate command option: {option}")
        options[option] = value
    return command[0], options


def _command_expected_evidence(
    command: object,
    *,
    binary_path: Path,
    circuit_path: Path,
    circuit: Mapping[str, object],
    entry: Mapping[str, object],
    execution: Mapping[str, object],
    manifest: Mapping[str, object],
) -> dict[str, object]:
    command_binary, options = _parse_command(command)
    _require(
        Path(command_binary).resolve(strict=True) == binary_path,
        f"{entry.get('name')} command binary mismatch",
    )
    required_options = {
        "--circuit",
        "--workload",
        "--qubits",
        "--depth",
        "--active-qubits",
        "--epochs",
        "--seed",
        "--precision",
        "--block-bits",
        "--ranks",
        "--controller-horizon",
        "--topology-digest",
        "--run-id",
        "--source-digest",
        "--build-digest",
        "--binary-digest",
        "--config-digest",
        "--coefficient-digest",
        "--controller-version",
        "--timing-mode",
        "--output-format",
        *runner._COEFFICIENT_OPTIONS.values(),
    }
    _require(
        set(options) == required_options,
        f"{entry.get('name')} command option inventory mismatch",
    )
    _require(
        Path(options["--circuit"]).resolve(strict=True) == circuit_path,
        f"{entry.get('name')} command circuit mismatch",
    )
    qubits = circuit.get("num_qubits")
    gates = circuit.get("gates")
    _require(
        isinstance(qubits, int)
        and not isinstance(qubits, bool)
        and isinstance(gates, list)
        and gates,
        f"{entry.get('name')} generated circuit geometry is invalid",
    )
    depth = len(gates)
    block_bits = min(8, qubits)
    expected_scalar_options = {
        "--workload": entry["workload_label"],
        "--qubits": str(qubits),
        "--depth": str(depth),
        "--active-qubits": str(min(3, qubits)),
        "--epochs": "1",
        "--seed": str(execution["seed"]),
        "--precision": str(execution["precision"]),
        "--block-bits": str(block_bits),
        "--ranks": str(execution["ranks"]),
        "--controller-horizon": str(execution["controller_horizon"]),
        "--topology-digest": str(execution["topology_digest"]),
        "--run-id": f"circuit-coverage:{entry['name']}",
        "--build-digest": manifest["build"]["digest"],
        "--binary-digest": manifest["binary"]["digest"],
        "--config-digest": manifest["config"]["digest"],
        "--coefficient-digest":
            manifest["controller"]["coefficient_digest"],
        "--controller-version": execution["controller_version"],
        "--timing-mode": execution["timing_mode"],
        "--output-format": "jsonl",
    }
    for option, expected in expected_scalar_options.items():
        _require(
            options[option] == expected,
            f"{entry.get('name')} command {option} mismatch",
        )
    coefficients = execution["policy_coefficients"]
    for field, option in runner._COEFFICIENT_OPTIONS.items():
        value = coefficients[field]
        expected = (
            "true" if value is True
            else "false" if value is False
            else str(value)
        )
        _require(
            options[option] == expected,
            f"{entry.get('name')} command {option} mismatch",
        )
    return {
        "source_digest": options["--source-digest"],
        "build_digest": options["--build-digest"],
        "binary_digest": options["--binary-digest"],
        "config_digest": options["--config-digest"],
        "coefficient_digest": options["--coefficient-digest"],
        "controller_version": options["--controller-version"],
        "workload_name": options["--workload"],
        "seed": int(options["--seed"]),
        "topology_digest": options["--topology-digest"],
        "topology_kind": options["--topology-digest"],
        "controller_horizon": int(options["--controller-horizon"]),
        "virtual_rank_count": int(options["--ranks"]),
        "num_qubits": qubits,
        "block_bits": block_bits,
        "precision": options["--precision"],
        "timing_scope": "excluded_deterministic_zero",
    }


def _traffic_summary(
    rows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    by_policy: dict[str, dict[str, int]] = {}
    traffic_fields = (
        "policy_routed_bytes",
        "policy_replica_bytes",
        "dense_static_equivalent_bytes",
        "communication_bytes",
        "total_charged_bytes",
        "observed_routed_state_bytes",
        "observed_message_count",
    )
    for row in rows:
        policy = row.get("policy")
        _require(isinstance(policy, str), "evidence policy must be a string")
        aggregate = by_policy.setdefault(
            policy, {field: 0 for field in traffic_fields}
        )
        for field in traffic_fields:
            value = row.get(field)
            _require(
                isinstance(value, int)
                and not isinstance(value, bool)
                and value >= 0,
                f"invalid traffic field: {field}",
            )
            aggregate[field] += value
    return {
        "by_policy": {
            policy: by_policy[policy] for policy in sorted(by_policy)
        },
        "certified_routed_bytes": by_policy[
            "certified_orbit_ownership"
        ]["policy_routed_bytes"],
        "full_replica_bytes": by_policy[
            "full_replica_sparse"
        ]["policy_replica_bytes"],
        "dense_static_equivalent_bytes": by_policy[
            "dense_static_range_partition"
        ]["dense_static_equivalent_bytes"],
        "fallback_total_charged_bytes": by_policy[
            "sparse_to_dense_fallback"
        ]["total_charged_bytes"],
        "observed_routed_state_bytes": by_policy[
            "certified_orbit_ownership"
        ]["observed_routed_state_bytes"],
        "observed_message_count": by_policy[
            "certified_orbit_ownership"
        ]["observed_message_count"],
    }


def _verify_manifest_seals(
    resolved: Path, manifest: Mapping[str, object], raw: bytes
) -> None:
    _require(
        raw == runner._canonical_json_bytes(manifest),
        "manifest file is not canonical JSON",
    )
    _require(
        manifest.get("self_digest_algorithm")
        == "sha256(canonical(domain,manifest-with-self_digest-null))",
        "manifest self-digest algorithm mismatch",
    )
    try:
        observed_self = runner._manifest_self_digest(manifest)
    except runner.CoverageError as error:
        raise SummaryError(str(error)) from error
    _require(
        manifest.get("self_digest") == observed_self,
        "manifest self digest mismatch",
    )
    seal_path = resolved.parent / "manifest.seal.json"
    seal_raw = seal_path.read_bytes()
    seal = runner._load_json_bytes(seal_raw, str(seal_path))
    _require(
        isinstance(seal, dict)
        and seal.get("schema_version") == 1
        and seal.get("seal")
        == "orbitscale-circuit-coverage-manifest-file-v1",
        "manifest file seal is invalid",
    )
    _require(
        seal_raw == runner._canonical_json_bytes(seal),
        "manifest file seal is not canonical JSON",
    )
    sealed_manifest = _verify_artifact_record(
        seal["manifest_file"], resolved.parent
    )
    _require(sealed_manifest == resolved, "seal targets a different manifest")


def _verify_inventory(
    root: Path, manifest: Mapping[str, object]
) -> dict[str, Mapping[str, object]]:
    inventory = manifest.get("inventory")
    _require(isinstance(inventory, dict), "manifest inventory is missing")
    _require(
        inventory.get("scope")
        == "all regular files under declared artifact roots",
        "inventory scope mismatch",
    )
    _require(
        inventory.get("roots") == list(runner._ARTIFACT_ROOTS),
        "inventory roots mismatch",
    )
    expected = inventory.get("files")
    _require(isinstance(expected, list), "inventory files must be an array")
    try:
        observed = runner._inventory(root)
    except runner.CoverageError as error:
        raise SummaryError(str(error)) from error
    _require(observed == expected, "artifact inventory is not exhaustive")
    by_path: dict[str, Mapping[str, object]] = {}
    for record in expected:
        _require(isinstance(record, dict), "inventory record must be an object")
        path = record.get("path")
        _require(
            isinstance(path, str) and path not in by_path,
            "inventory path is invalid or duplicated",
        )
        by_path[path] = record
    return by_path


def _same_file_identity(
    left: Mapping[str, object], right: Mapping[str, object]
) -> bool:
    return all(
        left.get(field) == right.get(field)
        for field in ("scope", "path", "bytes", "sha256")
    )


def _require_in_inventory(
    record: Mapping[str, object],
    inventory: Mapping[str, Mapping[str, object]],
) -> None:
    path = record.get("path")
    _require(
        isinstance(path, str) and path in inventory,
        f"artifact is absent from inventory: {path}",
    )
    _require(
        _same_file_identity(record, inventory[path]),
        f"artifact inventory identity mismatch: {path}",
    )


def _verify_campaign_inputs(
    root: Path,
    manifest: Mapping[str, object],
    inventory: Mapping[str, Mapping[str, object]],
) -> tuple[
    dict[str, object],
    Path,
    dict[str, object],
]:
    config_metadata = manifest.get("config")
    binary_metadata = manifest.get("binary")
    build_metadata = manifest.get("build")
    _require(
        isinstance(config_metadata, dict)
        and isinstance(binary_metadata, dict)
        and isinstance(build_metadata, dict),
        "config/binary/build metadata is incomplete",
    )
    config_path = _verify_external_record(config_metadata["file"])
    config_snapshot = _verify_artifact_record(
        config_metadata["snapshot"], root
    )
    _require_in_inventory(config_metadata["snapshot"], inventory)
    _require(
        config_snapshot.read_bytes() == config_path.read_bytes(),
        "config snapshot differs from sealed config input",
    )
    expected_config_digest = (
        f"sha256:{config_metadata['file']['sha256']}"
    )
    _require(
        config_metadata.get("digest") == expected_config_digest,
        "config digest mismatch",
    )
    try:
        config, config_bytes = runner._load_config(config_path)
    except runner.CoverageError as error:
        raise SummaryError(str(error)) from error
    _require(
        config_bytes == config_snapshot.read_bytes(),
        "parsed config differs from snapshot",
    )

    binary_path = _verify_external_record(binary_metadata["file"])
    _require(
        binary_metadata.get("digest")
        == f"sha256:{binary_metadata['file']['sha256']}",
        "binary digest mismatch",
    )
    build_identity_path = _verify_artifact_record(
        build_metadata["identity_file"], root
    )
    _require_in_inventory(build_metadata["identity_file"], inventory)
    build_identity = _load_json(build_identity_path)
    _require(
        build_identity == build_metadata.get("identity"),
        "build identity file differs from manifest",
    )
    _require(
        build_metadata.get("digest")
        == "sha256:" + hashlib.sha256(
            build_identity_path.read_bytes()
        ).hexdigest(),
        "build identity digest mismatch",
    )
    _require(
        build_identity.get("binary") == binary_metadata["file"],
        "build identity binary differs from manifest binary",
    )
    for record in build_identity.get("build_inputs", []):
        _verify_external_record(record)

    external_inputs = manifest.get("external_inputs")
    _require(
        isinstance(external_inputs, list),
        "external input inventory must be an array",
    )
    for record in external_inputs:
        _require(isinstance(record, dict), "external input record is invalid")
        _verify_external_record(record)
    paths = [record["path"] for record in external_inputs]
    _require(len(paths) == len(set(paths)), "external inputs contain duplicates")
    return config, binary_path, build_identity


def _verify_source_checkouts(
    manifest: Mapping[str, object],
) -> dict[str, Path]:
    source_checkouts = manifest.get("source_checkouts")
    _require(
        isinstance(source_checkouts, dict),
        "source checkout metadata is missing",
    )
    roots: dict[str, Path] = {}
    for label, expected_commit in (
        ("qasmbench", runner.PINNED_QASMBENCH_COMMIT),
        ("supermarq", runner.PINNED_SUPERMARQ_COMMIT),
    ):
        checkout = source_checkouts.get(label)
        _require(isinstance(checkout, dict), f"missing {label} checkout")
        _require(
            checkout.get("commit") == expected_commit
            and checkout.get("verified_head") == expected_commit,
            f"{label} commit provenance mismatch",
        )
        try:
            roots[label] = runner._verify_checkout(
                Path(str(checkout["path"])),
                label,
                expected_commit,
            )
        except runner.CoverageError as error:
            raise SummaryError(str(error)) from error
    return roots


def _verify_circuit(
    *,
    entry: Mapping[str, object],
    root: Path,
    inventory: Mapping[str, Mapping[str, object]],
    external_inputs: Mapping[str, Mapping[str, object]],
    config: Mapping[str, object],
    binary_path: Path,
    manifest: Mapping[str, object],
    source_roots: Mapping[str, Path],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    name = entry.get("name")
    _require(
        isinstance(name, str) and runner._SAFE_NAME.fullmatch(name),
        "circuit name is invalid",
    )
    files = entry.get("files")
    provenance = entry.get("provenance")
    _require(
        isinstance(files, dict) and isinstance(provenance, dict),
        f"{name} files/provenance metadata is missing",
    )
    source_path = _verify_external_record(files["source"])
    _require(
        str(source_path) in external_inputs
        and external_inputs[str(source_path)] == files["source"],
        f"{name} source is absent from external input inventory",
    )
    circuit_path = _verify_artifact_record(
        files["generated_circuit"], root
    )
    provenance_path = _verify_artifact_record(files["provenance"], root)
    evidence_path = _verify_artifact_record(files["evidence"], root)
    stderr_path = _verify_artifact_record(files["stderr"], root)
    for field in (
        "generated_circuit",
        "provenance",
        "evidence",
        "stderr",
    ):
        _require_in_inventory(files[field], inventory)

    sealed_provenance = _load_json(provenance_path)
    _require(
        provenance_path.read_bytes()
        == runner._canonical_json_bytes(sealed_provenance),
        f"{name} provenance is not canonical JSON",
    )
    _require(
        sealed_provenance == provenance,
        f"{name} provenance file differs from manifest",
    )
    _require(
        provenance.get("source_sha256") == files["source"]["sha256"],
        f"{name} source digest differs from provenance",
    )
    _require(
        provenance.get("converted_json_sha256")
        == files["generated_circuit"]["sha256"],
        f"{name} generated circuit digest differs from provenance",
    )
    source_commit = provenance.get("source_commit")
    if source_commit == runner.PINNED_QASMBENCH_COMMIT:
        expected_source = (
            source_roots["qasmbench"] / str(provenance["source_path"])
        ).resolve(strict=True)
    elif source_commit == runner.PINNED_SUPERMARQ_COMMIT:
        expected_source = (
            source_roots["supermarq"] / str(provenance["source_path"])
        ).resolve(strict=True)
    else:
        raise SummaryError(f"{name} has unknown source commit")
    _require(expected_source == source_path, f"{name} source path mismatch")
    _require(
        Path(str(provenance["converted_json_path"])).resolve(strict=True)
        == circuit_path,
        f"{name} generated circuit path mismatch",
    )

    circuit = _load_json(circuit_path)
    _require(
        circuit_path.read_bytes() == runner._canonical_json_bytes(circuit),
        f"{name} generated circuit is not canonical JSON",
    )
    gates = circuit.get("gates") if isinstance(circuit, dict) else None
    _require(isinstance(gates, list) and gates, f"{name} circuit is empty")
    _require(
        circuit.get("num_qubits") == entry.get("qubits")
        == provenance.get("num_qubits"),
        f"{name} qubit geometry mismatch",
    )
    _require(
        len(gates) == entry.get("depth") == provenance.get("gate_count"),
        f"{name} depth geometry mismatch",
    )
    _require(
        entry.get("block_bits") == min(8, int(entry["qubits"])),
        f"{name} block-bits rule mismatch",
    )

    execution = config["execution"]
    expected_contract = _command_expected_evidence(
        entry.get("command"),
        binary_path=binary_path,
        circuit_path=circuit_path,
        circuit=circuit,
        entry=entry,
        execution=execution,
        manifest=manifest,
    )
    _require(
        entry.get("evidence_contract") == expected_contract,
        f"{name} evidence contract differs from command",
    )
    _require(
        expected_contract["source_digest"]
        == f"sha256:{files['source']['sha256']}",
        f"{name} command source digest mismatch",
    )
    try:
        rows = runner._validate_rows(
            evidence_path.read_text(encoding="utf-8"),
            name,
            depth=len(gates),
            expected=expected_contract,
        )
    except runner.CoverageError as error:
        raise SummaryError(str(error)) from error
    _require(
        len(rows) == entry.get("evidence_rows"),
        f"{name} evidence row count mismatch",
    )
    _require(entry.get("exactness_pass") is True, f"{name} not marked exact")
    stderr = stderr_path.read_text(encoding="utf-8")
    _require(
        "orbitscale-run: PASS" in stderr,
        f"{name} stderr lacks PASS marker",
    )
    return circuit, rows


def summarize(manifest_path: Path) -> dict[str, object]:
    resolved = manifest_path.resolve(strict=True)
    root = resolved.parent
    raw = resolved.read_bytes()
    manifest = runner._load_json_bytes(raw, str(resolved))
    _require(
        isinstance(manifest, dict)
        and manifest.get("schema_version")
        == runner.MANIFEST_SCHEMA_VERSION
        and manifest.get("runner") == runner.RUNNER_VERSION,
        "manifest schema or runner version mismatch",
    )
    _require(
        manifest.get("all_exactness_pass") is True,
        "manifest is not marked exactness-pass",
    )
    _verify_manifest_seals(resolved, manifest, raw)
    inventory = _verify_inventory(root, manifest)
    config, binary_path, _ = _verify_campaign_inputs(
        root, manifest, inventory
    )
    source_roots = _verify_source_checkouts(manifest)
    for label in ("qasmbench", "supermarq"):
        checkout = manifest["source_checkouts"][label]
        configured = config["sources"][label]
        _require(
            checkout.get("url") == configured["url"]
            and checkout.get("commit") == configured["commit"],
            f"{label} checkout differs from frozen config",
        )
    controller = manifest.get("controller")
    _require(isinstance(controller, dict), "controller provenance is missing")
    execution = config["execution"]
    expected_coefficient_digest = runner.coefficient_digest(
        execution["policy_coefficients"],
        int(execution["controller_horizon"]),
        str(execution["topology_digest"]),
    )
    _require(
        controller.get("version") == execution["controller_version"]
        and controller.get("policy_coefficients")
        == execution["policy_coefficients"]
        and controller.get("coefficient_digest")
        == expected_coefficient_digest,
        "controller provenance mismatch",
    )
    external_inputs = {
        str(record["path"]): record
        for record in manifest["external_inputs"]
    }
    base_external_records = [
        manifest["config"]["file"],
        manifest["binary"]["file"],
        *manifest["build"]["identity"].get("build_inputs", []),
    ]
    for record in base_external_records:
        _require(
            external_inputs.get(str(record["path"])) == record,
            f"external input inventory omits {record['path']}",
        )
    circuits = manifest.get("circuits")
    _require(isinstance(circuits, list) and circuits, "circuits are missing")
    names = [entry.get("name") for entry in circuits if isinstance(entry, dict)]
    _require(
        len(names) == len(circuits) == len(set(names)),
        "circuit names are invalid or duplicated",
    )
    mode = manifest.get("mode")
    contract = manifest.get("coverage_contract")
    _require(
        isinstance(contract, dict)
        and contract.get("frozen_qasmbench_circuits") == 6
        and contract.get("frozen_supermarq_circuits") == 2
        and contract.get("full_circuit_count") == 8,
        "coverage contract mismatch",
    )
    if mode == "full":
        expected_entries = [
            *config["qasmbench"],
            *config["supermarq"],
        ]
        _require(
            len(circuits) == 8
            and manifest.get("coverage_eligible") is True
            and all(entry.get("coverage_eligible") is True for entry in circuits),
            "full campaign circuit contract mismatch",
        )
        _require(
            [
                (
                    entry.get("name"),
                    entry.get("role"),
                    entry.get("workload_label"),
                )
                for entry in circuits
            ]
            == [
                (
                    entry["name"],
                    entry["role"],
                    entry["workload_label"],
                )
                for entry in expected_entries
            ],
            "full campaign identities differ from frozen config",
        )
    elif mode == "smoke":
        _require(
            len(circuits) == 1
            and manifest.get("coverage_eligible") is False
            and circuits[0].get("coverage_eligible") is False,
            "smoke campaign eligibility contract mismatch",
        )
        _require(
            (
                circuits[0].get("name"),
                circuits[0].get("role"),
                circuits[0].get("workload_label"),
                contract.get("smoke_fixture"),
            )
            == (
                "smoke-qasmbench-qft-n4",
                "smoke-only",
                "external:qasmbench:qft_n4_smoke",
                runner.SMOKE_QASM_PATH,
            ),
            "smoke fixture identity mismatch",
        )
    else:
        raise SummaryError("manifest mode must be full or smoke")

    circuit_summaries: list[dict[str, object]] = []
    total_rows = 0
    maximum_relative_l2 = 0.0
    maximum_absolute_error = 0.0
    observed_source_paths: set[str] = set()
    for entry in circuits:
        circuit, rows = _verify_circuit(
            entry=entry,
            root=root,
            inventory=inventory,
            external_inputs=external_inputs,
            config=config,
            binary_path=binary_path,
            manifest=manifest,
            source_roots=source_roots,
        )
        fallback_rows = [
            row
            for row in rows
            if row["policy"] == "sparse_to_dense_fallback"
        ]
        conversion_epochs = [
            int(row["epoch_index"])
            for row in fallback_rows
            if row.get("converted_to_dense") is True
        ]
        max_relative_l2 = max(float(row["relative_l2"]) for row in rows)
        max_absolute_error = max(
            float(row["max_absolute_error"]) for row in rows
        )
        maximum_relative_l2 = max(maximum_relative_l2, max_relative_l2)
        maximum_absolute_error = max(
            maximum_absolute_error, max_absolute_error
        )
        total_rows += len(rows)
        provenance = entry["provenance"]
        observed_source_paths.add(str(entry["files"]["source"]["path"]))
        circuit_summaries.append(
            {
                "name": entry["name"],
                "role": entry["role"],
                "workload_label": entry["workload_label"],
                "coverage_eligible": entry["coverage_eligible"],
                "qubits": circuit["num_qubits"],
                "depth": len(circuit["gates"]),
                "block_bits": entry["block_bits"],
                "evidence_rows": len(rows),
                "policies": sorted(runner.EXPECTED_POLICIES),
                "representation_conversion_count": len(conversion_epochs),
                "first_conversion_epoch": (
                    min(conversion_epochs) if conversion_epochs else None
                ),
                "terminal_measurements_removed":
                    provenance["terminal_measurements_removed"],
                "barriers_ignored": provenance.get("barriers_ignored", 0),
                "max_relative_l2": max_relative_l2,
                "max_absolute_error": max_absolute_error,
                "semantic_violations": 0,
                "exactness_pass": True,
                "traffic": _traffic_summary(rows),
                "circuit_digest": rows[0]["circuit_digest"],
                "source_sha256": provenance["source_sha256"],
                "generated_circuit_sha256":
                    provenance["converted_json_sha256"],
            }
        )
    expected_external_paths = {
        str(record["path"]) for record in base_external_records
    } | observed_source_paths
    _require(
        set(external_inputs) == expected_external_paths,
        "external input inventory contains missing or unexpected files",
    )
    inventory_digest = "sha256:" + hashlib.sha256(
        runner._canonical_json_bytes(manifest["inventory"])
    ).hexdigest()
    return {
        "schema_version": 2,
        "summary": SUMMARY_VERSION,
        "mode": mode,
        "coverage_eligible": manifest["coverage_eligible"],
        "manifest_self_digest": manifest["self_digest"],
        "inventory_digest": inventory_digest,
        "config_digest": manifest["config"]["digest"],
        "binary_digest": manifest["binary"]["digest"],
        "build_digest": manifest["build"]["digest"],
        "controller_version": manifest["controller"]["version"],
        "coefficient_digest":
            manifest["controller"]["coefficient_digest"],
        "source_commits": {
            key: value["commit"]
            for key, value in manifest["source_checkouts"].items()
        },
        "circuit_count": len(circuit_summaries),
        "evidence_rows": total_rows,
        "max_relative_l2": maximum_relative_l2,
        "max_absolute_error": maximum_absolute_error,
        "all_exactness_pass": True,
        "semantic_violations": 0,
        "circuits": circuit_summaries,
    }


_TEX_DIGIT_NAMES = {
    "0": "Zero",
    "1": "One",
    "2": "Two",
    "3": "Three",
    "4": "Four",
    "5": "Five",
    "6": "Six",
    "7": "Seven",
    "8": "Eight",
    "9": "Nine",
}


def _macro_component(name: str) -> str:
    pieces = re.findall(r"[A-Za-z]+|[0-9]+", name)
    _require(bool(pieces), "cannot construct TeX macro name")
    return "".join(
        (
            piece[0].upper() + piece[1:]
            if piece[0].isalpha()
            else "".join(_TEX_DIGIT_NAMES[digit] for digit in piece)
        )
        for piece in pieces
    )


def _float_tex(value: object) -> str:
    numeric = float(value)
    _require(math.isfinite(numeric), "cannot emit non-finite TeX value")
    return format(numeric, ".17g")


def render_tex(summary: Mapping[str, object]) -> bytes:
    circuits = summary["circuits"]
    total_conversions = sum(
        int(circuit["representation_conversion_count"])
        for circuit in circuits
    )
    lines = [
        "% Generated by summarize_orbitscale_circuit_coverage.py.",
        "% Input manifest and every inventoried byte were revalidated.",
        "% FirstConversionEpoch=-1 denotes no representation conversion.",
        (
            "\\providecommand{\\OrbitScaleCoverageCircuitCount}"
            f"{{{summary['circuit_count']}}}"
        ),
        (
            "\\providecommand{\\OrbitScaleCoverageEvidenceRows}"
            f"{{{summary['evidence_rows']}}}"
        ),
        (
            "\\providecommand{\\OrbitScaleCoverageMaxRelativeLTwo}"
            f"{{{_float_tex(summary['max_relative_l2'])}}}"
        ),
        (
            "\\providecommand{\\OrbitScaleCoverageMaxAbsoluteError}"
            f"{{{_float_tex(summary['max_absolute_error'])}}}"
        ),
        (
            "\\providecommand{\\OrbitScaleCoverageConversionCount}"
            f"{{{total_conversions}}}"
        ),
    ]
    for circuit in circuits:
        prefix = "\\OrbitScaleCoverage" + _macro_component(circuit["name"])
        traffic = circuit["traffic"]
        first_epoch = circuit["first_conversion_epoch"]
        values = {
            "Qubits": circuit["qubits"],
            "Depth": circuit["depth"],
            "EvidenceRows": circuit["evidence_rows"],
            "RepresentationConversions":
                circuit["representation_conversion_count"],
            "FirstConversionEpoch":
                -1 if first_epoch is None else first_epoch,
            "CertifiedRoutedBytes": traffic["certified_routed_bytes"],
            "FullReplicaBytes": traffic["full_replica_bytes"],
            "DenseStaticEquivalentBytes":
                traffic["dense_static_equivalent_bytes"],
            "FallbackChargedBytes":
                traffic["fallback_total_charged_bytes"],
            "MaxRelativeLTwo": _float_tex(circuit["max_relative_l2"]),
            "MaxAbsoluteError":
                _float_tex(circuit["max_absolute_error"]),
        }
        for suffix, value in values.items():
            lines.append(
                f"\\providecommand{{{prefix}{suffix}}}{{{value}}}"
            )
    lines.extend(
        [
            "\\pgfplotstableread[col sep=comma]{",
            (
                "circuit,qubits,depth,evidenceRows,conversionCount,"
                "firstConversionEpoch,certifiedRoutedBytes,"
                "fullReplicaBytes,denseStaticEquivalentBytes,"
                "fallbackChargedBytes,maxRelativeLTwo,maxAbsoluteError"
            ),
        ]
    )
    for circuit in circuits:
        traffic = circuit["traffic"]
        first_epoch = circuit["first_conversion_epoch"]
        values = (
            _macro_component(circuit["name"]),
            circuit["qubits"],
            circuit["depth"],
            circuit["evidence_rows"],
            circuit["representation_conversion_count"],
            -1 if first_epoch is None else first_epoch,
            traffic["certified_routed_bytes"],
            traffic["full_replica_bytes"],
            traffic["dense_static_equivalent_bytes"],
            traffic["fallback_total_charged_bytes"],
            _float_tex(circuit["max_relative_l2"]),
            _float_tex(circuit["max_absolute_error"]),
        )
        lines.append(",".join(str(value) for value in values))
    lines.extend(
        [
            "}\\OrbitScaleCoverageCircuitData",
            "",
        ]
    )
    return "\n".join(lines).encode("utf-8")


def _validate_derived_output(path: Path, manifest_path: Path) -> Path:
    resolved = path.resolve()
    root = manifest_path.resolve(strict=True).parent
    _require(
        resolved not in {
            manifest_path.resolve(strict=True),
            root / "manifest.seal.json",
        },
        "derived output cannot overwrite a campaign seal",
    )
    for root_name in runner._ARTIFACT_ROOTS:
        try:
            resolved.relative_to(root / root_name)
        except ValueError:
            continue
        raise SummaryError(
            "derived output must be outside sealed artifact roots"
        )
    return resolved


def _parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Revalidate and summarize sealed circuit coverage"
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tex-output", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    try:
        result = summarize(arguments.manifest)
        encoded = runner._canonical_json_bytes(result)
        output_path: Path | None = None
        tex_path: Path | None = None
        if arguments.output is not None:
            output_path = _validate_derived_output(
                arguments.output, arguments.manifest
            )
        if arguments.tex_output is not None:
            tex_path = _validate_derived_output(
                arguments.tex_output, arguments.manifest
            )
        if output_path is not None and tex_path is not None:
            _require(
                output_path != tex_path,
                "--output and --tex-output must differ",
            )
        if output_path is not None:
            runner._atomic_write(output_path, encoded)
        if tex_path is not None:
            runner._atomic_write(tex_path, render_tex(result))
        print(encoded.decode("utf-8"), end="")
        return 0
    except (
        SummaryError,
        runner.CoverageError,
        OSError,
        KeyError,
        TypeError,
        json.JSONDecodeError,
    ) as error:
        raise SystemExit(f"circuit coverage summary failed: {error}") from error


if __name__ == "__main__":
    raise SystemExit(main())
