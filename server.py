"""
OncoStat-Omics Starlette/Uvicorn REST API & Static Studio Server.

Endpoints:
  GET  /api/health                  -> Service health & engine metadata
  GET  /api/cohorts                 -> Available built-in benchmark cohorts
  GET  /api/analyze                 -> Full Empirical Bayes DE + ComBat + GSEA + Cox Survival validation JSON
  GET  /api/gene/{symbol}           -> Single-gene expression distribution + KM survival + Cox HR
  POST /api/upload                  -> Upload custom RNA-Seq counts CSV + clinical metadata CSV
  GET  /api/report/pdf              -> Download publication-grade Executive Biostatistics PDF Report
  GET  /api/export/de.csv           -> Download full Differential Expression table as CSV
  GET  /api/export/validation.csv   -> Download External Validation patient risk scores as CSV
  GET  /api/sample-csv/{kind}       -> Download sample counts or clinical CSV template
"""

from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, FileResponse
from starlette.routing import Route, Mount
from starlette.staticfiles import StaticFiles
from starlette.requests import Request

from oncostat.cohort_simulator import COHORT_SPECS, generate_oncology_cohort
from oncostat.pipeline import run_full_pipeline, parse_custom_csvs
from oncostat.biomarker_survival import inspect_single_gene
from oncostat.pdf_report import generate_biostatistics_pdf

# In-memory state cache for fast gene drill-downs and exports
_STATE: dict = {
    "cache": {},
    "custom_dataset": None,
    "last_key": None,
}


def _get_or_run(
    cohort_id: str = "nsclc_io",
    fdr: float = 0.05,
    lfc: float = 1.0,
    combat: bool = True,
    max_genes: int = 12,
) -> dict:
    key = (cohort_id, round(fdr, 4), round(lfc, 3), bool(combat), int(max_genes))
    if cohort_id != "custom_upload" and key in _STATE["cache"]:
        _STATE["last_key"] = key
        return _STATE["cache"][key]
    if cohort_id == "custom_upload" and key in _STATE["cache"]:
        _STATE["last_key"] = key
        return _STATE["cache"][key]

    custom_ds = _STATE["custom_dataset"] if cohort_id == "custom_upload" else None
    if cohort_id == "custom_upload" and custom_ds is None:
        cohort_id = "nsclc_io"

    res = run_full_pipeline(
        cohort_id=cohort_id,
        fdr_threshold=fdr,
        lfc_threshold=lfc,
        apply_combat=combat,
        max_sig_genes=max_genes,
        custom_dataset=custom_ds,
    )
    _STATE["cache"][key] = res
    _STATE["last_key"] = key
    return res


def _serialize_result(res: dict) -> dict:
    de_df = res["_internal"]["de_table"]
    enr_df = res["_internal"]["enrichment_table"]

    de_records = []
    for _, r in de_df.iterrows():
        de_records.append({
            "gene": str(r["gene"]),
            "pathway": str(r["pathway"]).replace("HALLMARK_", "").replace("_", " ").title(),
            "avg_expr": float(r["avg_expr"]),
            "log2_fc": float(r["log2_fc"]),
            "s2_ordinary": float(r["s2_ordinary"]),
            "s2_moderated": float(r["s2_moderated"]),
            "t_ordinary": float(r["t_ordinary"]),
            "t_moderated": float(r["t_moderated"]),
            "p_value": float(r["p_value"]),
            "fdr_bh": float(r["fdr_bh"]),
            "q_storey": float(r["q_storey"]),
            "p_bonferroni": float(r["p_bonferroni"]),
            "neg_log10_fdr": float(r["neg_log10_fdr"]),
            "status": str(r["status"]),
        })

    enr_records = enr_df.to_dict(orient="records")
    surv_clean = {k: v for k, v in res["survival"].items() if k != "validation_scores_df"}

    return {
        "meta": res["meta"],
        "table1": res["table1"],
        "qc": res["qc"],
        "pca_before": res["pca_before"],
        "pca_after": res["pca_after"],
        "de": {
            "summary": res["de"]["summary"],
            "pvalue_histogram": res["de"]["pvalue_histogram"],
            "genes": de_records,
        },
        "enrichment": {
            "table": enr_records,
            "curves": res["enrichment"]["curves"],
            "ranked_metric": res["enrichment"]["ranked_metric"],
        },
        "survival": surv_clean,
    }


def _parse_params(request: Request) -> tuple[str, float, float, bool, int]:
    qp = request.query_params
    cohort = qp.get("cohort", "nsclc_io")
    fdr = min(max(float(qp.get("fdr", "0.05")), 1e-4), 0.5)
    lfc = min(max(float(qp.get("lfc", "1.0")), 0.0), 4.0)
    combat = qp.get("combat", "true").lower() in ("true", "1", "yes")
    max_genes = min(max(int(qp.get("max_genes", "12")), 4), 24)
    return cohort, fdr, lfc, combat, max_genes


async def api_health(request: Request):
    return JSONResponse({
        "status": "ok",
        "service": "OncoStat-Omics",
        "version": "1.0.0",
        "cohorts": list(COHORT_SPECS.keys()),
    })


async def api_cohorts(request: Request):
    items = [
        {"id": s["id"], "name": s["name"], "cancer_type": s["cancer_type"], "n_total": s["n_discovery"] + s["n_validation"]}
        for s in COHORT_SPECS.values()
    ]
    if _STATE["custom_dataset"] is not None:
        sp = _STATE["custom_dataset"]["spec"]
        items.append({"id": "custom_upload", "name": sp["name"], "cancer_type": sp["cancer_type"], "n_total": _STATE["custom_dataset"]["counts"].shape[1]})
    return JSONResponse({"cohorts": items})


async def api_analyze(request: Request):
    try:
        cohort, fdr, lfc, combat, max_genes = _parse_params(request)
        res = _get_or_run(cohort, fdr, lfc, combat, max_genes)
        return JSONResponse(_serialize_result(res))
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_gene_detail(request: Request):
    gene = request.path_params["symbol"]
    try:
        cohort, fdr, lfc, combat, max_genes = _parse_params(request)
        res = _get_or_run(cohort, fdr, lfc, combat, max_genes)
        internal = res["_internal"]
        info = inspect_single_gene(gene, internal["expr_active"], internal["clinical_df"], internal["de_table"])
        return JSONResponse(info)
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_upload(request: Request):
    try:
        form = await request.form()
        counts_file = form.get("counts_csv")
        clinical_file = form.get("clinical_csv")
        cohort_name = str(form.get("cohort_name") or "Uploaded Custom Cohort")
        if counts_file is None or clinical_file is None:
            return JSONResponse({"error": "Both 'counts_csv' and 'clinical_csv' files are required."}, status_code=400)
        counts_bytes = await counts_file.read()
        clinical_bytes = await clinical_file.read()
        ds = parse_custom_csvs(counts_bytes, clinical_bytes, name=cohort_name)
        _STATE["custom_dataset"] = ds
        # Clear any stale custom_upload cache entries
        for k in [k for k in _STATE["cache"] if k[0] == "custom_upload"]:
            del _STATE["cache"][k]
        res = _get_or_run("custom_upload", 0.05, 1.0, True, 12)
        return JSONResponse(_serialize_result(res))
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_report_pdf(request: Request):
    cohort, fdr, lfc, combat, max_genes = _parse_params(request)
    res = _get_or_run(cohort, fdr, lfc, combat, max_genes)
    pdf_bytes = generate_biostatistics_pdf(res)
    fname = f"OncoStat_Report_{cohort}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


async def api_export_de_csv(request: Request):
    cohort, fdr, lfc, combat, max_genes = _parse_params(request)
    res = _get_or_run(cohort, fdr, lfc, combat, max_genes)
    csv_text = res["_internal"]["de_table"].to_csv(index=False)
    return Response(
        content=csv_text.encode("utf-8"),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="OncoStat_DE_{cohort}.csv"'},
    )


async def api_export_val_csv(request: Request):
    cohort, fdr, lfc, combat, max_genes = _parse_params(request)
    res = _get_or_run(cohort, fdr, lfc, combat, max_genes)
    csv_text = res["_internal"]["validation_scores_df"].to_csv(index=False)
    return Response(
        content=csv_text.encode("utf-8"),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="OncoStat_ValidationScores_{cohort}.csv"'},
    )


async def api_sample_csv(request: Request):
    kind = request.path_params["kind"]
    ds = generate_oncology_cohort("nsclc_io")
    if kind == "counts":
        csv_text = ds["counts"].to_csv()
        fname = "sample_rnaseq_counts.csv"
    elif kind == "clinical":
        csv_text = ds["clinical"].reset_index().to_csv(index=False)
        fname = "sample_clinical_metadata.csv"
    else:
        return JSONResponse({"error": "Use 'counts' or 'clinical'."}, status_code=404)
    return Response(
        content=csv_text.encode("utf-8"),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


async def index_page(request: Request):
    return FileResponse(str(ROOT / "web" / "index.html"))


routes = [
    Route("/", index_page),
    Route("/api/health", api_health),
    Route("/api/cohorts", api_cohorts),
    Route("/api/analyze", api_analyze),
    Route("/api/gene/{symbol}", api_gene_detail),
    Route("/api/upload", api_upload, methods=["POST"]),
    Route("/api/report/pdf", api_report_pdf),
    Route("/api/export/de.csv", api_export_de_csv),
    Route("/api/export/validation.csv", api_export_val_csv),
    Route("/api/sample-csv/{kind}", api_sample_csv),
    Mount("/static", app=StaticFiles(directory=str(ROOT / "web")), name="static"),
]

app = Starlette(debug=False, routes=routes)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8095, log_level="info")
