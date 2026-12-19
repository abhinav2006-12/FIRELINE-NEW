"""Upload, adapt (with deduplication), evaluate, and download briefings via Adaption Labs.

Follows the official Adaption documentation at https://docs.adaptionlabs.ai:
  - Auth: ADAPTION_API_KEY environment variable (Bearer token)
  - Upload (REST): POST /api/v1/datasets/upload/initiate -> PUT presigned URL
                   -> POST /api/v1/datasets/{dataset_id}/upload/complete
                   (or SDK: client.datasets.upload_file)
  - Adapt: POST /api/v1/datasets/{dataset_id}/adapt
           with column_mapping={"prompt": "prompt", "completion": "completion"}
           and recipe_specification={"recipes": {"deduplication": True}}
  - Poll:  GET /api/v1/datasets/{dataset_id}/status
  - Eval:  GET /api/v1/datasets/{dataset_id}/evaluation
  - Save:  GET /api/v1/datasets/{dataset_id}/download?fileFormat=csv

Usage:
    set ADAPTION_API_KEY=pt_live_...
    python src/adaption_step.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import unquote, urlparse

import requests

API_BASE_URL = "https://api.prod.adaptionlabs.ai"
DEFAULT_INPUT_CSV = Path("data/briefings.csv")
DEFAULT_OUTPUT_DIR = Path("data/adapted")
DEFAULT_FILE_FORMAT = "csv"
REQUIRED_COLUMNS = ("prompt", "completion")
ENV_API_KEY = "ADAPTION_API_KEY"

INGEST_READY_STATUSES = {"ready", "succeeded", "awaiting_input"}
TERMINAL_OK_STATUSES = {"ready", "succeeded"}
TERMINAL_FAIL_STATUSES = {"failed", "error", "cancelled"}


class AdaptionStepError(RuntimeError):
    """Raised when an Adaption workflow step fails with an actionable message."""


def _validate_input_csv(csv_path: Path) -> int:
    """Validate that input CSV exists and contains prompt & completion columns."""
    if not csv_path.exists():
        raise AdaptionStepError(
            f"Input file not found: {csv_path}. "
            "Create it with at least 'prompt' and 'completion' columns before running."
        )
    if not csv_path.is_file():
        raise AdaptionStepError(f"Input path is not a file: {csv_path}")

    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise AdaptionStepError(f"Input CSV has no header row: {csv_path}")
            headers = {h.strip() for h in reader.fieldnames if h}
            missing = [c for c in REQUIRED_COLUMNS if c not in headers]
            if missing:
                raise AdaptionStepError(
                    f"Input CSV {csv_path} is missing required column(s): {missing}. "
                    f"Found columns: {sorted(headers)}"
                )
            row_count = sum(1 for _ in reader)
    except OSError as exc:
        raise AdaptionStepError(f"Failed to read input CSV {csv_path}: {exc}") from exc

    if row_count == 0:
        raise AdaptionStepError(f"Input CSV {csv_path} has headers but 0 data rows.")
    return row_count


def _get_api_key() -> str:
    """Read ADAPTION_API_KEY from the environment."""
    key = os.environ.get(ENV_API_KEY, "").strip()
    if not key:
        raise AdaptionStepError(
            f"Environment variable {ENV_API_KEY} is not set. "
            f"Set it before running, e.g. in PowerShell: $env:{ENV_API_KEY}='pt_live_...'"
        )
    return key


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _format_http_error(resp: requests.Response, context: str) -> str:
    detail = ""
    try:
        payload = resp.json()
        if isinstance(payload, dict):
            detail = str(
                payload.get("detail")
                or payload.get("message")
                or payload.get("error")
                or payload
            )
    except ValueError:
        detail = resp.text.strip()[:400]

    hint = ""
    if resp.status_code in (401, 403):
        hint = f" Check that {ENV_API_KEY} is valid and has permission for this action."
    elif resp.status_code == 404:
        hint = " Verify the dataset ID and API endpoint URL."
    elif resp.status_code == 429:
        hint = " Rate limit hit; wait briefly and retry."

    return f"{context} failed (HTTP {resp.status_code}): {detail or resp.reason}.{hint}"


def _extract_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _format_error_data(error_data: Any) -> str:
    if not error_data:
        return "no error details provided"
    if isinstance(error_data, dict):
        parts = [
            f"{k}={error_data[k]}"
            for k in ("level", "code", "message")
            if error_data.get(k) is not None
        ]
        return ", ".join(parts) if parts else str(error_data)
    parts = []
    for k in ("level", "code", "message"):
        val = getattr(error_data, k, None)
        if val is not None:
            parts.append(f"{k}={val}")
    return ", ".join(parts) if parts else str(error_data)


def print_evaluation(evaluation: Any) -> None:
    """Print before/after quality evaluation metrics from Adaption."""
    status = _extract_attr_or_key(evaluation, "status", "unknown")
    quality = _extract_attr_or_key(evaluation, "quality")

    print("\n=== Adaption Dataset Evaluation ===")
    print(f"Evaluation status : {status}")
    if quality is None:
        print("Quality metrics   : not available (status may be pending, skipped, or failed).")
        return

    grade_before = _extract_attr_or_key(quality, "grade_before", "n/a")
    grade_after = _extract_attr_or_key(quality, "grade_after", "n/a")
    score_before = _extract_attr_or_key(quality, "score_before", "n/a")
    score_after = _extract_attr_or_key(quality, "score_after", "n/a")
    improvement = _extract_attr_or_key(quality, "improvement_percent")
    percentile = _extract_attr_or_key(quality, "percentile_after")

    print(f"Grade (before -> after): {grade_before} -> {grade_after}")
    print(f"Score (before -> after): {score_before} -> {score_after} (0-10 scale)")
    if improvement is not None:
        print(f"Relative improvement   : {improvement}%")
    if percentile is not None:
        print(f"Percentile after       : {percentile}")
    print("===================================\n")


def _normalize_eval_dict(evaluation: Any) -> Dict[str, Any]:
    if isinstance(evaluation, dict):
        return evaluation
    if hasattr(evaluation, "model_dump"):
        return evaluation.model_dump()
    if hasattr(evaluation, "to_dict"):
        return evaluation.to_dict()
    quality = _extract_attr_or_key(evaluation, "quality")
    q_dict: Optional[Dict[str, Any]] = None
    if quality is not None:
        q_dict = {
            "grade_before": _extract_attr_or_key(quality, "grade_before"),
            "score_before": _extract_attr_or_key(quality, "score_before"),
            "grade_after": _extract_attr_or_key(quality, "grade_after"),
            "score_after": _extract_attr_or_key(quality, "score_after"),
            "improvement_percent": _extract_attr_or_key(quality, "improvement_percent"),
            "percentile_after": _extract_attr_or_key(quality, "percentile_after"),
        }
    return {
        "status": _extract_attr_or_key(evaluation, "status"),
        "quality": q_dict,
    }


def _poll_status_fn(
    get_status_fn: Any,
    dataset_id: str,
    phase: str,
    done_statuses: set[str],
    poll_interval_s: float,
    timeout_s: float,
    accept_row_count: bool = False,
) -> Any:
    start = time.monotonic()
    last_line = ""
    while True:
        status_obj = get_status_fn(dataset_id)
        status = str(_extract_attr_or_key(status_obj, "status", "")).lower()
        row_count = _extract_attr_or_key(status_obj, "row_count")
        progress = _extract_attr_or_key(status_obj, "progress")

        pct = _extract_attr_or_key(progress, "percent")
        proc = _extract_attr_or_key(progress, "processed_rows")
        tot = _extract_attr_or_key(progress, "total_rows")

        prog_str = ""
        if pct is not None:
            prog_str = f" ({pct}%)"
        elif proc is not None and tot is not None:
            prog_str = f" ({proc}/{tot} rows)"

        line = f"[{phase}] dataset={dataset_id} status={status}{prog_str}"
        if line != last_line:
            print(line, flush=True)
            last_line = line

        if status in TERMINAL_FAIL_STATUSES:
            err = _format_error_data(_extract_attr_or_key(status_obj, "error_data"))
            raise AdaptionStepError(f"{phase} failed for dataset {dataset_id}: {err}")

        if status in done_statuses:
            return status_obj

        if accept_row_count and row_count is not None and status not in ("pending", "running", "processing"):
            return status_obj

        elapsed = time.monotonic() - start
        if elapsed >= timeout_s:
            raise AdaptionStepError(
                f"Timed out after {timeout_s:.0f}s waiting for {phase} on dataset {dataset_id} "
                f"(last status: '{status}')."
            )
        time.sleep(poll_interval_s)


def _run_via_rest(
    api_key: str,
    input_csv: Path,
    output_dir: Path,
    file_format: str,
    dataset_name: str,
    poll_interval_s: float,
    timeout_s: float,
    base_url: str = API_BASE_URL,
) -> Tuple[Path, Optional[Dict[str, Any]]]:
    """Execute full upload -> adapt (deduplication) -> eval -> download flow via REST API."""
    base = base_url.rstrip("/")
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {api_key}"})

    # 1a. Initiate pre-signed upload
    print(f"Initiating upload for {input_csv} ...")
    try:
        init_resp = session.post(
            f"{base}/api/v1/datasets/upload/initiate",
            json={"name": dataset_name, "file_format": "csv"},
            timeout=60,
        )
    except requests.RequestException as exc:
        raise AdaptionStepError(f"Network error initiating upload: {exc}") from exc
    if not init_resp.ok:
        raise AdaptionStepError(_format_http_error(init_resp, "Upload initiate"))

    init_data = init_resp.json()
    upload_url = init_data.get("upload_url")
    dataset_id = init_data.get("dataset_id")
    s3_key = init_data.get("s3_key")
    if not upload_url:
        raise AdaptionStepError(
            f"Upload initiate response missing 'upload_url': {init_data}"
        )
    if not s3_key:
        s3_key = unquote(urlparse(upload_url).path.lstrip("/"))

    # 1b. PUT raw bytes directly to the pre-signed S3 URL (without Bearer auth header)
    file_bytes = input_csv.read_bytes()
    file_size = len(file_bytes)
    sha256_hex = _sha256_file(input_csv)
    print(f"Uploading {file_size} bytes to pre-signed URL ...")
    try:
        put_resp = requests.put(
            upload_url,
            data=file_bytes,
            headers={"Content-Type": "text/csv"},
            timeout=180,
        )
    except requests.RequestException as exc:
        raise AdaptionStepError(f"Network error uploading file bytes: {exc}") from exc
    if not put_resp.ok:
        raise AdaptionStepError(
            f"Pre-signed upload PUT failed (HTTP {put_resp.status_code}): {put_resp.text[:300]}"
        )

    # 1c. Complete upload and trigger ingestion
    complete_payload: Dict[str, Any] = {
        "s3_key": s3_key,
        "name": dataset_name,
        "file_format": "csv",
        "file_size_bytes": file_size,
        "sha256": sha256_hex,
    }

    complete_url = (
        f"{base}/api/v1/datasets/{dataset_id}/upload/complete"
        if dataset_id
        else f"{base}/api/v1/datasets/upload/complete"
    )
    print("Completing upload ...")
    try:
        comp_resp = session.post(complete_url, json=complete_payload, timeout=60)
    except requests.RequestException as exc:
        raise AdaptionStepError(f"Network error completing upload: {exc}") from exc
    if not comp_resp.ok:
        raise AdaptionStepError(_format_http_error(comp_resp, "Upload complete"))

    comp_data = comp_resp.json()
    dataset_id = comp_data.get("dataset_id") or dataset_id
    if not dataset_id:
        raise AdaptionStepError(
            f"Upload complete response missing 'dataset_id': {comp_data}"
        )
    print(f"Uploaded dataset_id={dataset_id}")

    def _get_status(ds_id: str) -> Dict[str, Any]:
        try:
            r = session.get(f"{base}/api/v1/datasets/{ds_id}/status", timeout=60)
        except requests.RequestException as exc:
            raise AdaptionStepError(f"Network error polling status for {ds_id}: {exc}") from exc
        if not r.ok:
            raise AdaptionStepError(_format_http_error(r, f"Get status ({ds_id})"))
        return r.json()

    # Wait for upload ingestion
    _poll_status_fn(
        _get_status,
        dataset_id=dataset_id,
        phase="ingest",
        done_statuses=INGEST_READY_STATUSES,
        poll_interval_s=poll_interval_s,
        timeout_s=timeout_s,
        accept_row_count=True,
    )

    # 2. Trigger adapt step with deduplication
    adapt_body = {
        "training_type": "instruction_dataset",
        "column_mapping": {
            "prompt": "prompt",
            "completion": "completion",
        },
        "recipe_specification": {
            "recipes": {
                "deduplication": True,
            }
        },
        "estimate": False,
    }
    print(f"Starting adapt step (deduplication=True) on dataset {dataset_id} ...")
    try:
        adapt_resp = session.post(
            f"{base}/api/v1/datasets/{dataset_id}/adapt",
            json=adapt_body,
            timeout=60,
        )
    except requests.RequestException as exc:
        raise AdaptionStepError(f"Network error starting adapt step: {exc}") from exc
    if not adapt_resp.ok:
        raise AdaptionStepError(_format_http_error(adapt_resp, "Adapt start"))

    adapt_data = adapt_resp.json()
    run_id = adapt_data.get("run_id")
    target_dataset_id = (
        adapt_data.get("output_dataset_id")
        or adapt_data.get("dataset_id")
        or dataset_id
    )
    print(
        f"Adapt run started (run_id={run_id or 'n/a'}, target_dataset_id={target_dataset_id})"
    )

    # 3. Wait for adaptation completion
    return _finish_dataset_rest(
        session=session,
        base=base,
        target_dataset_id=target_dataset_id,
        output_dir=output_dir,
        file_format=file_format,
        poll_interval_s=poll_interval_s,
        timeout_s=timeout_s,
    )


def _finish_dataset_rest(
    session: requests.Session,
    base: str,
    target_dataset_id: str,
    output_dir: Path,
    file_format: str,
    poll_interval_s: float,
    timeout_s: float,
) -> Tuple[Path, Optional[Dict[str, Any]]]:
    """Poll an already-started Adaption dataset to completion, print eval, and download."""
    def _get_status(ds_id: str) -> Dict[str, Any]:
        try:
            r = session.get(f"{base}/api/v1/datasets/{ds_id}/status", timeout=60)
        except requests.RequestException as exc:
            raise AdaptionStepError(f"Network error polling status for {ds_id}: {exc}") from exc
        if not r.ok:
            raise AdaptionStepError(_format_http_error(r, f"Get status ({ds_id})"))
        return r.json()

    _poll_status_fn(
        _get_status,
        dataset_id=target_dataset_id,
        phase="adapt",
        done_statuses=TERMINAL_OK_STATUSES,
        poll_interval_s=poll_interval_s,
        timeout_s=timeout_s,
    )

    # 4. Fetch & print before/after evaluation
    eval_dict: Optional[Dict[str, Any]] = None
    eval_deadline = time.monotonic() + min(120.0, timeout_s)
    while True:
        try:
            eval_resp = session.get(
                f"{base}/api/v1/datasets/{target_dataset_id}/evaluation",
                timeout=60,
            )
        except requests.RequestException as exc:
            print(f"Warning: could not fetch evaluation due to network error: {exc}")
            break
        if not eval_resp.ok:
            print(f"Warning: {_format_http_error(eval_resp, 'Get evaluation')}")
            break
        eval_dict = eval_resp.json()
        ev_status = str(eval_dict.get("status", "")).lower()
        if ev_status in ("pending", "running") and time.monotonic() < eval_deadline:
            print(f"[evaluation] status={ev_status}, waiting ...")
            time.sleep(poll_interval_s)
            continue
        print_evaluation(eval_dict)
        break

    # 5. Download adapted dataset into data/adapted/
    output_dir.mkdir(parents=True, exist_ok=True)
    ext = "tar.gz" if file_format == "parquet" else file_format
    out_path = output_dir / f"briefings_adapted.{ext}"
    print(f"Downloading adapted dataset ({file_format}) to {out_path} ...")
    try:
        dl_resp = session.get(
            f"{base}/api/v1/datasets/{target_dataset_id}/download",
            params={"fileFormat": file_format},
            stream=True,
            timeout=180,
        )
    except requests.RequestException as exc:
        raise AdaptionStepError(f"Network error downloading adapted dataset: {exc}") from exc
    if not dl_resp.ok:
        raise AdaptionStepError(_format_http_error(dl_resp, "Dataset download"))

    with out_path.open("wb") as f:
        for chunk in dl_resp.iter_content(chunk_size=65536):
            if chunk:
                f.write(chunk)

    if eval_dict is not None:
        eval_path = output_dir / "evaluation.json"
        eval_path.write_text(json.dumps(eval_dict, indent=2), encoding="utf-8")

    print(f"Saved adapted dataset to {out_path}")
    return out_path, eval_dict


def _run_via_sdk(
    api_key: str,
    input_csv: Path,
    output_dir: Path,
    file_format: str,
    poll_interval_s: float,
    timeout_s: float,
) -> Tuple[Path, Optional[Dict[str, Any]]]:
    """Execute full flow using the official `adaption` Python SDK."""
    from adaption import Adaption  # type: ignore[import-not-found]

    client = Adaption(api_key=api_key)

    print(f"Uploading {input_csv} via Adaption SDK ...")
    try:
        dataset = client.datasets.upload_file(str(input_csv))
    except Exception as exc:
        raise AdaptionStepError(f"SDK upload failed: {exc}") from exc

    dataset_id = _extract_attr_or_key(dataset, "dataset_id")
    if not dataset_id:
        raise AdaptionStepError(f"SDK upload_file did not return dataset_id: {dataset}")
    print(f"Uploaded dataset_id={dataset_id}")

    _poll_status_fn(
        client.datasets.get_status,
        dataset_id=dataset_id,
        phase="ingest",
        done_statuses=INGEST_READY_STATUSES,
        poll_interval_s=poll_interval_s,
        timeout_s=timeout_s,
        accept_row_count=True,
    )

    print(f"Starting adapt step (deduplication=True) on dataset {dataset_id} ...")
    try:
        run = client.datasets.adapt(
            dataset_id,
            training_type="instruction_dataset",
            column_mapping={"prompt": "prompt", "completion": "completion"},
            recipe_specification={"recipes": {"deduplication": True}},
            estimate=False,
        )
    except Exception as exc:
        raise AdaptionStepError(f"SDK adapt step failed: {exc}") from exc

    run_id = _extract_attr_or_key(run, "run_id")
    target_dataset_id = (
        _extract_attr_or_key(run, "output_dataset_id")
        or _extract_attr_or_key(run, "dataset_id")
        or dataset_id
    )
    print(
        f"Adapt run started (run_id={run_id or 'n/a'}, target_dataset_id={target_dataset_id})"
    )

    _poll_status_fn(
        client.datasets.get_status,
        dataset_id=target_dataset_id,
        phase="adapt",
        done_statuses=TERMINAL_OK_STATUSES,
        poll_interval_s=poll_interval_s,
        timeout_s=timeout_s,
    )

    eval_dict: Optional[Dict[str, Any]] = None
    eval_deadline = time.monotonic() + min(120.0, timeout_s)
    while True:
        try:
            evaluation = client.datasets.get_evaluation(target_dataset_id)
        except Exception as exc:
            print(f"Warning: could not fetch evaluation via SDK: {exc}")
            break
        ev_status = str(_extract_attr_or_key(evaluation, "status", "")).lower()
        if ev_status in ("pending", "running") and time.monotonic() < eval_deadline:
            print(f"[evaluation] status={ev_status}, waiting ...")
            time.sleep(poll_interval_s)
            continue
        print_evaluation(evaluation)
        eval_dict = _normalize_eval_dict(evaluation)
        break

    output_dir.mkdir(parents=True, exist_ok=True)
    ext = "tar.gz" if file_format == "parquet" else file_format
    out_path = output_dir / f"briefings_adapted.{ext}"
    print(f"Downloading adapted dataset ({file_format}) to {out_path} ...")
    try:
        client.datasets.download(
            target_dataset_id,
            file_format=file_format,
        ).write_to_file(str(out_path))
    except Exception as exc:
        raise AdaptionStepError(f"SDK download failed: {exc}") from exc

    if eval_dict is not None:
        (output_dir / "evaluation.json").write_text(
            json.dumps(eval_dict, indent=2), encoding="utf-8"
        )

    print(f"Saved adapted dataset to {out_path}")
    return out_path, eval_dict


def run_adaption_step(
    input_csv: Path = DEFAULT_INPUT_CSV,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    file_format: str = DEFAULT_FILE_FORMAT,
    dataset_name: str = "fireline-briefings",
    poll_interval_s: float = 5.0,
    timeout_s: float = 600.0,
    transport: str = "auto",
) -> Tuple[Path, Optional[Dict[str, Any]]]:
    """Run the end-to-end Adaption pipeline for data/briefings.csv."""
    api_key = _get_api_key()
    n_rows = _validate_input_csv(input_csv)
    print(f"Validated {input_csv} ({n_rows} row(s), columns={REQUIRED_COLUMNS}).")

    mode = transport.lower().strip()
    if mode == "sdk":
        try:
            import adaption  # noqa: F401  # type: ignore[import-not-found]
        except ImportError as exc:
            raise AdaptionStepError(
                "The 'adaption' SDK is not installed. Install with `pip install adaption` "
                "or run with `--transport rest`."
            ) from exc
        return _run_via_sdk(api_key, input_csv, output_dir, file_format, poll_interval_s, timeout_s)

    if mode == "rest":
        return _run_via_rest(
            api_key, input_csv, output_dir, file_format, dataset_name, poll_interval_s, timeout_s
        )

    # auto: prefer official SDK if installed, otherwise use documented REST endpoints
    try:
        import adaption  # noqa: F401  # type: ignore[import-not-found]
        print("Using installed `adaption` Python SDK.")
        return _run_via_sdk(api_key, input_csv, output_dir, file_format, poll_interval_s, timeout_s)
    except ImportError:
        print("`adaption` SDK not installed; using documented Adaption REST API.")
        return _run_via_rest(
            api_key, input_csv, output_dir, file_format, dataset_name, poll_interval_s, timeout_s
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Upload data/briefings.csv to Adaption, run adapt with deduplication, print eval, and download."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV, help="Path to briefings CSV")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output folder for adapted dataset")
    parser.add_argument("--format", dest="file_format", choices=["csv", "jsonl", "json", "parquet"], default=DEFAULT_FILE_FORMAT)
    parser.add_argument("--name", default="fireline-briefings", help="Dataset name in Adaption")
    parser.add_argument("--poll-interval", type=float, default=5.0, help="Seconds between status polls")
    parser.add_argument("--timeout", type=float, default=600.0, help="Max wait time in seconds")
    parser.add_argument("--transport", choices=["auto", "sdk", "rest"], default="auto", help="Use Adaption SDK, REST API, or auto-detect")
    parser.add_argument("--resume-dataset-id", default=None, help="Resume polling/eval/download for an existing Adaption dataset ID")
    args = parser.parse_args()

    try:
        if args.resume_dataset_id:
            api_key = _get_api_key()
            session = requests.Session()
            session.headers.update({"Authorization": f"Bearer {api_key}"})
            _finish_dataset_rest(
                session=session,
                base=API_BASE_URL.rstrip("/"),
                target_dataset_id=args.resume_dataset_id,
                output_dir=args.output_dir,
                file_format=args.file_format,
                poll_interval_s=args.poll_interval,
                timeout_s=args.timeout,
            )
            return 0
        run_adaption_step(
            input_csv=args.input,
            output_dir=args.output_dir,
            file_format=args.file_format,
            dataset_name=args.name,
            poll_interval_s=args.poll_interval,
            timeout_s=args.timeout,
            transport=args.transport,
        )
        return 0
    except AdaptionStepError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Cancelled by user.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
