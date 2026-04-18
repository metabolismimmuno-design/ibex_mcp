"""FastMCP server for Ibex VHH / antibody structure prediction on Modal.

Ibex (https://github.com/prescient-design/ibex) is Prescient Design's
antibody structure prediction tool supporting VHH (nanobody), conventional
antibodies (VH+VL), and TCR.

License: Genentech Apache 2.0 Non-Commercial (research use only).

Wraps ~/biomodals/modal_ibex.py (deployed once via `modal deploy`) and
exposes 6 tools:
  ibex_predict        — submit single VHH/antibody structure prediction (async)
  ibex_predict_batch  — submit batch prediction via CSV (async)
  ibex_get_status     — poll Modal FunctionCall state
  ibex_get_result     — fetch PDB / ZIP files
  ibex_cancel         — cancel a running job
  ibex_list_jobs      — list recent jobs (newest first)

Requires:
  modal deploy ~/biomodals/modal_ibex.py
once before first use, and weights pre-seeded to Modal Volume 'ibex-weights'
(run: modal run ~/biomodals/modal_ibex.py --seed-weights).

Prediction modes:
  Single VHH:    ibex_predict(fv_heavy="QVQLVE...", output_dir="/abs/path")
  Single Ab:     ibex_predict(fv_heavy="...", fv_light="...", output_dir="...")
  Batch (CSV):   ibex_predict_batch(csv_content="id,fv_heavy,fv_light\\n...",
                                    output_dir="...")

Notes:
- VHH: only fv_heavy needed; fv_light = None or "".
- apo=True predicts unbound conformation (for docking start structures).
- use_abodybuilder3=True switches to ABodyBuilder3 (faster, slightly less accurate).
- refine=True adds OpenMM energy minimization (~2x slower).
- Output: PDB bytes (single) or ZIP containing PDB files (batch).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastmcp import FastMCP

from utils import (
    JobStore,
    SchemaError,
    classify_modal_exception,
    ensure_cache_dirs,
    extract_zip_to_dir,
    generate_job_id,
    log_path,
    make_error,
    make_success,
    require_absolute_path,
    setup_paths,
    summarize_files,
    utcnow_iso,
    validate_run_name,
)

setup_paths()
ensure_cache_dirs()

mcp = FastMCP("ibex_mcp")
store = JobStore()

IBEX_APP = "ibex"
IBEX_SINGLE_FN = "predict_single"
IBEX_BATCH_FN = "predict_batch_csv"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _lookup_ibex_function(fn_name: str):
    """Resolve a deployed Ibex Modal function. Lazy import."""
    import modal  # noqa: WPS433

    try:
        return modal.Function.from_name(IBEX_APP, fn_name)
    except AttributeError:
        return modal.Function.lookup(IBEX_APP, fn_name)


def _resolve_run_dir(output_dir: str, run_name: Optional[str]) -> Dict[str, Any]:
    out_abs = require_absolute_path(output_dir, "output_dir")
    out_abs.mkdir(parents=True, exist_ok=True)
    if run_name is None:
        from datetime import datetime
        run_name = datetime.now().strftime("%y%m%d%H%M")
    else:
        validate_run_name(run_name)
    run_dir = (out_abs / run_name).resolve()
    return {"output_dir": str(out_abs), "run_name": run_name, "run_dir": str(run_dir)}


def _refresh_modal_state(data: Dict[str, Any]) -> Dict[str, Any]:
    """Poll Modal once for pending/running jobs; update state if done."""
    if data.get("status") not in ("pending", "running"):
        return data

    call_id = data.get("modal_call_id")
    if not call_id:
        return data

    try:
        import modal  # noqa: WPS433

        call = modal.FunctionCall.from_id(call_id)
        try:
            call.get(timeout=0)
        except TimeoutError:
            if data.get("status") == "pending":
                return store.update(data["job_id"], status="running")
            return data
        except Exception as exc:
            err = classify_modal_exception(exc)
            return store.update(
                data["job_id"],
                status="failed",
                error=err,
                finished_at=utcnow_iso(),
            )

        return store.update(
            data["job_id"],
            status="completed",
            finished_at=utcnow_iso(),
        )
    except ImportError:
        return store.update(
            data["job_id"],
            status="failed",
            error=make_error("MODAL_NOT_INSTALLED",
                             "modal python package not available in MCP env"),
            finished_at=utcnow_iso(),
        )


# ---------------------------------------------------------------------------
# Tool: ibex_predict  (single VHH or antibody)
# ---------------------------------------------------------------------------

@mcp.tool()
def ibex_predict(
    fv_heavy: str,
    output_dir: str,
    fv_light: Optional[str] = None,
    name: str = "prediction",
    use_abodybuilder3: bool = False,
    apo: bool = False,
    refine: bool = False,
    run_name: Optional[str] = None,
) -> dict:
    """Submit a single VHH or antibody structure prediction job (async).

    Ibex supports VHH (nanobody), conventional Ab (VH+VL), and TCR.
    License: Genentech NC Apache 2.0 — research/non-commercial use only.

    Modes:
      VHH:     provide fv_heavy only (fv_light = None or "")
      Full Ab: provide both fv_heavy and fv_light

    Conformation:
      holo (default): bound conformation, better for docking pose scoring
      apo:            unbound conformation, better as docking starting structure

    All file paths must be absolute.

    Args:
        fv_heavy: Heavy chain / VHH amino acid sequence (required).
        output_dir: Absolute directory where output PDB is saved.
        fv_light: Light chain sequence for conventional Ab; omit for VHH.
        name: Output filename prefix (default: "prediction").
        use_abodybuilder3: Use ABodyBuilder3 model (faster, slightly less accurate).
        apo: Predict apo (unbound) conformation instead of holo (bound).
        refine: Apply OpenMM energy minimization (~2x slower, more accurate).
        run_name: Sub-folder under output_dir. Defaults to YYMMDDHHMM timestamp.

    Returns:
        On success: {"status": "ok", "job_id", "run_dir", "modal_call_id",
                     "name", "mode", "warnings", "next_step"}.
        On error: {"status": "error", "error_code", "message", ...}.
    """
    warnings: List[str] = []

    try:
        if not fv_heavy or not fv_heavy.strip():
            raise SchemaError("INVALID_PARAM", "fv_heavy cannot be empty")

        # Validate sequence characters
        valid_aa = set("ACDEFGHIKLMNPQRSTVWYacdefghiklmnpqrstvwy")
        bad = set(fv_heavy) - valid_aa
        if bad:
            raise SchemaError(
                "INVALID_SEQUENCE",
                f"fv_heavy contains non-amino-acid characters: {bad}",
            )
        if fv_light:
            bad_l = set(fv_light) - valid_aa
            if bad_l:
                raise SchemaError(
                    "INVALID_SEQUENCE",
                    f"fv_light contains non-amino-acid characters: {bad_l}",
                )

        run_info = _resolve_run_dir(output_dir, run_name)

        if refine:
            warnings.append("refine=True: ~2x slower due to OpenMM minimization.")
        if apo:
            warnings.append("apo=True: predicting unbound conformation.")

    except SchemaError as e:
        return e.as_response()

    mode = "VHH" if not fv_light else "Ab"
    job_id = generate_job_id()

    try:
        fn = _lookup_ibex_function(IBEX_SINGLE_FN)
    except Exception as e:
        return make_error(
            "MODAL_LOOKUP_FAILED",
            f"Could not resolve modal function '{IBEX_APP}.{IBEX_SINGLE_FN}'. "
            f"Did you run 'modal deploy ~/biomodals/modal_ibex.py'? "
            f"Error: {type(e).__name__}: {e}",
        )

    try:
        call = fn.spawn(
            fv_heavy=fv_heavy,
            fv_light=fv_light or None,
            name=name,
            use_abodybuilder3=use_abodybuilder3,
            apo=apo,
            refine=refine,
        )
    except Exception as e:
        return classify_modal_exception(e)

    modal_call_id = getattr(call, "object_id", None) or str(call)
    created_at = utcnow_iso()

    data = {
        "job_id": job_id,
        "created_at": created_at,
        "updated_at": created_at,
        "status": "pending",
        "modal_call_id": modal_call_id,
        "mode": "single",
        "antibody_mode": mode,
        "name": name,
        "use_abodybuilder3": use_abodybuilder3,
        "apo": apo,
        "refine": refine,
        "output_dir": run_info["output_dir"],
        "run_name": run_info["run_name"],
        "run_dir": run_info["run_dir"],
        "log_path": str(log_path(job_id)),
        "warnings": warnings,
    }
    store.create(job_id, data)

    model_label = "ABodyBuilder3" if use_abodybuilder3 else "Ibex"
    return make_success(
        job_id=job_id,
        state="pending",
        run_dir=run_info["run_dir"],
        modal_call_id=modal_call_id,
        name=name,
        mode=mode,
        model=model_label,
        log_path=str(log_path(job_id)),
        warnings=warnings,
        next_step=(
            f"Call ibex_get_status('{job_id}') to poll. "
            f"Typical runtime: ~2-5 min ({model_label}, {mode}, {'apo' if apo else 'holo'}). "
            f"Call ibex_get_result('{job_id}') when completed."
        ),
    )


# ---------------------------------------------------------------------------
# Tool: ibex_predict_batch  (CSV input → ZIP output)
# ---------------------------------------------------------------------------

@mcp.tool()
def ibex_predict_batch(
    csv_content: str,
    output_dir: str,
    use_abodybuilder3: bool = False,
    apo: bool = False,
    run_name: Optional[str] = None,
) -> dict:
    """Submit a batch VHH / antibody prediction job via CSV input (async).

    CSV must contain columns: id, fv_heavy, fv_light
    For VHH, leave fv_light empty.

    Example CSV:
        id,fv_heavy,fv_light
        vhh_001,QVQLVESGG...,
        ab_001,EVQLVESG...,DIQMTQSP...

    All file paths must be absolute.

    Args:
        csv_content: CSV string with columns id, fv_heavy, fv_light.
        output_dir: Absolute directory where extracted PDB files are saved.
        use_abodybuilder3: Use ABodyBuilder3 model instead of Ibex.
        apo: Predict apo (unbound) conformation.
        run_name: Sub-folder under output_dir. Defaults to YYMMDDHHMM timestamp.

    Returns:
        On success: {"status": "ok", "job_id", "run_dir", "modal_call_id",
                     "n_sequences", "warnings", "next_step"}.
        On error: {"status": "error", "error_code", "message", ...}.
    """
    warnings: List[str] = []

    try:
        if not csv_content or not csv_content.strip():
            raise SchemaError("INVALID_PARAM", "csv_content cannot be empty")

        # Count sequences in CSV (rough estimate from rows)
        lines = [ln for ln in csv_content.strip().splitlines() if ln.strip()]
        n_sequences = max(0, len(lines) - 1)  # subtract header
        if n_sequences == 0:
            raise SchemaError("INVALID_PARAM", "CSV contains no data rows")
        if n_sequences > 100:
            warnings.append(
                f"Large batch ({n_sequences} sequences); runtime will be proportionally longer."
            )

        run_info = _resolve_run_dir(output_dir, run_name)

        if apo:
            warnings.append("apo=True: predicting unbound conformations.")

    except SchemaError as e:
        return e.as_response()

    job_id = generate_job_id()

    try:
        fn = _lookup_ibex_function(IBEX_BATCH_FN)
    except Exception as e:
        return make_error(
            "MODAL_LOOKUP_FAILED",
            f"Could not resolve modal function '{IBEX_APP}.{IBEX_BATCH_FN}'. "
            f"Did you run 'modal deploy ~/biomodals/modal_ibex.py'? "
            f"Error: {type(e).__name__}: {e}",
        )

    try:
        call = fn.spawn(
            csv_content=csv_content,
            use_abodybuilder3=use_abodybuilder3,
            apo=apo,
        )
    except Exception as e:
        return classify_modal_exception(e)

    modal_call_id = getattr(call, "object_id", None) or str(call)
    created_at = utcnow_iso()

    data = {
        "job_id": job_id,
        "created_at": created_at,
        "updated_at": created_at,
        "status": "pending",
        "modal_call_id": modal_call_id,
        "mode": "batch",
        "n_sequences": n_sequences,
        "use_abodybuilder3": use_abodybuilder3,
        "apo": apo,
        "output_dir": run_info["output_dir"],
        "run_name": run_info["run_name"],
        "run_dir": run_info["run_dir"],
        "log_path": str(log_path(job_id)),
        "warnings": warnings,
    }
    store.create(job_id, data)

    model_label = "ABodyBuilder3" if use_abodybuilder3 else "Ibex"
    return make_success(
        job_id=job_id,
        state="pending",
        run_dir=run_info["run_dir"],
        modal_call_id=modal_call_id,
        n_sequences=n_sequences,
        model=model_label,
        log_path=str(log_path(job_id)),
        warnings=warnings,
        next_step=(
            f"Call ibex_get_status('{job_id}') to poll. "
            f"Batch of {n_sequences} sequences on {model_label}; "
            f"typical ~2-5 min/sequence. "
            f"Call ibex_get_result('{job_id}') when completed."
        ),
    )


# ---------------------------------------------------------------------------
# Tool: ibex_get_status
# ---------------------------------------------------------------------------

@mcp.tool()
def ibex_get_status(job_id: str) -> dict:
    """Return the current status of a submitted Ibex job.

    Side effect: if the job is pending/running, polls Modal once; promotes
    to completed/failed if the FunctionCall has finished.

    Args:
        job_id: The id returned from ibex_predict or ibex_predict_batch.

    Returns:
        {"status": "ok", "job_id", "state", "created_at", "elapsed_sec",
         "mode", "modal_call_id", "run_dir", "error", "warnings"}
    """
    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id {job_id!r}")

    data = _refresh_modal_state(data)

    try:
        from datetime import datetime
        created = datetime.strptime(data["created_at"], "%Y-%m-%dT%H:%M:%SZ")
        elapsed = int((datetime.utcnow() - created).total_seconds())
    except Exception:
        elapsed = None

    return make_success(
        job_id=job_id,
        state=data.get("status"),
        created_at=data.get("created_at"),
        updated_at=data.get("updated_at"),
        elapsed_sec=elapsed,
        mode=data.get("mode"),
        antibody_mode=data.get("antibody_mode"),
        modal_call_id=data.get("modal_call_id"),
        run_dir=data.get("run_dir"),
        error=data.get("error"),
        warnings=data.get("warnings", []),
    )


# ---------------------------------------------------------------------------
# Tool: ibex_get_result
# ---------------------------------------------------------------------------

@mcp.tool()
def ibex_get_result(job_id: str) -> dict:
    """Fetch results for a completed Ibex job.

    For single predictions: downloads PDB bytes from Modal, saves to run_dir.
    For batch predictions: downloads ZIP bytes, extracts PDB files to run_dir.
    Subsequent calls re-read from disk.

    Args:
        job_id: The id returned from ibex_predict or ibex_predict_batch.

    Returns:
        {"status": "ok", "job_id", "run_dir", "pdb_files", "files"}
    """
    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id {job_id!r}")

    data = _refresh_modal_state(data)
    if data.get("status") != "completed":
        return make_error(
            "JOB_NOT_COMPLETED",
            f"Job {job_id} is in state={data.get('status')}",
            state=data.get("status"),
            modal_error=data.get("error"),
        )

    run_dir = Path(data["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    mode = data.get("mode", "single")

    # Check if already downloaded
    existing_pdbs = list(run_dir.glob("**/*.pdb"))

    if not existing_pdbs:
        try:
            import modal  # noqa: WPS433
            call = modal.FunctionCall.from_id(data["modal_call_id"])
            result = call.get(timeout=60)
        except Exception as e:
            return classify_modal_exception(e)

        if mode == "single":
            # result is PDB bytes
            if not isinstance(result, (bytes, bytearray)):
                return make_error(
                    "UNEXPECTED_OUTPUT",
                    f"Expected bytes from Modal predict_single, got {type(result).__name__}",
                )
            name = data.get("name", "prediction")
            model_label = "abb3" if data.get("use_abodybuilder3") else "ibex"
            pdb_path = run_dir / f"{name}_{model_label}.pdb"
            pdb_path.write_bytes(bytes(result))
            existing_pdbs = [pdb_path]
        else:
            # result is ZIP bytes
            if not isinstance(result, (bytes, bytearray)):
                return make_error(
                    "UNEXPECTED_OUTPUT",
                    f"Expected bytes from Modal predict_batch_csv, got {type(result).__name__}",
                )
            extract_zip_to_dir(bytes(result), run_dir)
            existing_pdbs = list(run_dir.glob("**/*.pdb"))

    pdb_files = sorted(str(p) for p in run_dir.glob("**/*.pdb"))
    files = summarize_files(run_dir)

    return make_success(
        job_id=job_id,
        run_dir=str(run_dir),
        pdb_files=pdb_files,
        n_structures=len(pdb_files),
        files=files,
    )


# ---------------------------------------------------------------------------
# Tool: ibex_cancel
# ---------------------------------------------------------------------------

@mcp.tool()
def ibex_cancel(job_id: str) -> dict:
    """Cancel a running Ibex job via modal.FunctionCall.cancel().

    Args:
        job_id: The id returned from ibex_predict or ibex_predict_batch.

    Returns:
        {"status": "ok", "job_id", "state"} or an error response.
    """
    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id {job_id!r}")

    if data.get("status") in ("completed", "failed", "cancelled"):
        return make_success(
            job_id=job_id,
            state=data["status"],
            message="Job is already terminal; nothing to cancel.",
        )

    try:
        import modal  # noqa: WPS433
        call = modal.FunctionCall.from_id(data["modal_call_id"])
        call.cancel()
    except Exception as e:
        return make_error("CANCEL_FAILED", f"{type(e).__name__}: {e}", job_id=job_id)

    store.update(job_id, status="cancelled", finished_at=utcnow_iso())
    return make_success(job_id=job_id, state="cancelled")


# ---------------------------------------------------------------------------
# Tool: ibex_list_jobs
# ---------------------------------------------------------------------------

@mcp.tool()
def ibex_list_jobs(status: Optional[str] = None, limit: int = 20) -> dict:
    """List Ibex jobs, newest first.

    Args:
        status: Filter to one of pending|running|completed|failed|cancelled.
        limit: Max number of entries to return (default 20).

    Returns:
        {"status": "ok", "jobs": [...], "count": int}
    """
    if status is not None and status not in {
        "pending", "running", "completed", "failed", "cancelled",
    }:
        return make_error(
            "INVALID_PARAM",
            f"status must be pending|running|completed|failed|cancelled, got {status!r}",
        )
    if not isinstance(limit, int) or limit <= 0:
        return make_error("INVALID_PARAM", f"limit must be positive int, got {limit!r}")

    entries = store.list_all(status=status, limit=limit)
    brief = [
        {
            "job_id": d.get("job_id"),
            "state": d.get("status"),
            "mode": d.get("mode"),
            "antibody_mode": d.get("antibody_mode"),
            "name": d.get("name"),
            "n_sequences": d.get("n_sequences"),
            "created_at": d.get("created_at"),
            "run_dir": d.get("run_dir"),
            "modal_call_id": d.get("modal_call_id"),
        }
        for d in entries
    ]
    return make_success(jobs=brief, count=len(brief))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
