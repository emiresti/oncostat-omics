"""
Export static precomputed JSON bundles for the zero-install GitHub Pages live studio
(https://emiresti.github.io/oncostat-omics/).
"""

from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from server import _serialize_result
from oncostat.pipeline import run_full_pipeline
from oncostat.biomarker_survival import inspect_single_gene


def build_static_bundle() -> None:
    out_dir = ROOT / "docs" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    for cohort_id in ("nsclc_io", "tnbc_cr"):
        for combat in (True, False):
            tag = "on" if combat else "off"
            res = run_full_pipeline(cohort_id=cohort_id, fdr_threshold=0.05, lfc_threshold=1.0, apply_combat=combat, max_sig_genes=12)
            payload = _serialize_result(res)
            # Attach validation patient rows for client-side CSV export
            payload["validation_rows"] = res["_internal"]["validation_scores_df"].to_dict(orient="records")

            # Precompute single-gene deep-dive profiles for top 90 DE genes + all signature & leading-edge genes!
            if combat:
                internal = res["_internal"]
                genes_to_pack = list(dict.fromkeys(
                    internal["de_table"]["gene"].head(90).tolist()
                    + [g["gene"] for g in res["survival"]["signature_genes"]]
                    + [g for c in res["enrichment"]["curves"].values() for g in c["leading_edge_genes"]]
                ))
                gene_profiles = {}
                for sym in genes_to_pack:
                    gene_profiles[sym] = inspect_single_gene(sym, internal["expr_active"], internal["clinical_df"], internal["de_table"])
                with open(out_dir / f"{cohort_id}_genes.json", "w", encoding="utf-8") as f:
                    json.dump(gene_profiles, f, separators=(",", ":"))

            with open(out_dir / f"{cohort_id}_combat_{tag}.json", "w", encoding="utf-8") as f:
                json.dump(payload, f, separators=(",", ":"))
            print(f"Exported {cohort_id}_combat_{tag}.json ({len(payload['de']['genes'])} genes)")


if __name__ == "__main__":
    build_static_bundle()
