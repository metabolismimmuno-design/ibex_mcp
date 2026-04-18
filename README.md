# ibex_mcp

FastMCP wrapper for Ibex VHH / antibody / TCR structure prediction on Modal.

[Ibex](https://github.com/prescient-design/ibex) is Prescient Design's
antibody structure prediction tool supporting VHH (nanobody), conventional
antibodies (VH+VL), and TCR.

> **License notice**: Ibex is released under the Genentech Apache 2.0
> Non-Commercial license. **Research use only.**

Wraps `~/biomodals/modal_ibex.py` via the Modal Python SDK so calls return
immediately with a job id, and results (PDB / ZIP) can be fetched later.

## Tools

- `ibex_predict(fv_heavy, fv_light=None, output_dir, ...)` — single
  VHH / antibody structure prediction (async).
- `ibex_predict_batch(csv_content, output_dir, ...)` — batch prediction via
  CSV (async).
- `ibex_get_status(job_id)` — poll Modal once, promote pending→running→
  completed/failed.
- `ibex_get_result(job_id)` — fetch PDB (single) or ZIP of PDBs (batch).
- `ibex_cancel(job_id)` — cancel via `modal.FunctionCall.cancel()`.
- `ibex_list_jobs(status=None, limit=20)` — list persisted jobs, newest first.

## Prerequisites

1. `modal` CLI installed and authenticated (`modal token new`).
2. Deploy the Ibex app once before using this MCP:
   ```bash
   modal deploy ~/biomodals/modal_ibex.py
   ```
3. Pre-seed model weights to Modal Volume `ibex-weights`:
   ```bash
   modal run ~/biomodals/modal_ibex.py --seed-weights
   ```

## Prediction modes

```python
# Single VHH (only fv_heavy needed):
ibex_predict(fv_heavy="QVQLVE...", output_dir="/abs/path")

# Single conventional antibody (VH + VL):
ibex_predict(fv_heavy="...", fv_light="...", output_dir="/abs/path")

# Batch (CSV):
ibex_predict_batch(
    csv_content="id,fv_heavy,fv_light\n...",
    output_dir="/abs/path",
)
```

## Options

| Option                   | Effect                                                   |
| ------------------------ | -------------------------------------------------------- |
| `apo=True`               | Predicts unbound conformation (for docking start)        |
| `use_abodybuilder3=True` | Switch to ABodyBuilder3 (faster, slightly less accurate) |
| `refine=True`            | Add OpenMM energy minimization (~2× slower)              |

## Notes

- VHH: only `fv_heavy` needed; `fv_light = None` or `""`.
- Output: PDB bytes (single) or ZIP containing PDB files (batch).
