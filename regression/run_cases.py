"""Run the package on prepared inputs and compare with stored reference outputs.

The data are not part of the repository. A case file lists, per case, the network-input images
and the reference outputs:

    {"suite": "A", "cases": [
        {"id": "case-1",
         "inputs": {"b0_masked": "...", "t1_masked": "...", "dilated_mask": "...", "brain_mask": "..."},
         "reference": {"vdm_mm": "...", "b0_corrected": "...", "fieldmap_hz": "... (optional)"}}]}

usage: python regression/run_cases.py CASES.json OUT_DIR [--device cuda|cpu]
                                       [--deterministic | --cudnn-benchmark]

--cudnn-benchmark reproduces the cuDNN setting of the original in-domain test run.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import criteria  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases")
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--cudnn-benchmark", action="store_true")
    a = ap.parse_args()

    from vdmnet.fieldmap import make_fieldmap
    from vdmnet.historical.normalization import build_network_inputs, subject_norm_stats
    from vdmnet.inference import configure_torch, geometry_from, run, save_volume
    from vdmnet.tools import ToolRunner
    from vdmnet.weights import load_model

    spec = json.loads(Path(a.cases).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = configure_torch(a.device, a.deterministic, cudnn_benchmark=a.cudnn_benchmark)
    model = load_model(device=dev)
    report = {"suite": spec.get("suite"), "device": a.device, "deterministic": a.deterministic,
              "cudnn_benchmark": a.cudnn_benchmark, "cases": []}
    for case in spec["cases"]:
        f, ref = case["inputs"], case["reference"]
        x = build_network_inputs(f["b0_masked"], f["t1_masked"], f["dilated_mask"], f["brain_mask"],
                                 subject_norm_stats(f["b0_masked"], f["t1_masked"]))
        r = run(model, x, dev)
        geom = geometry_from(f["b0_masked"])
        d = out / case["id"]
        d.mkdir(exist_ok=True)
        save_volume(r["vdm_mm"], geom, d / "vdm_mm.nii.gz")
        save_volume(r["b0_corrected"], geom, d / "b0_corrected.nii.gz")
        rec = {"id": case["id"],
               "vdm_mm": criteria.compare_vdm(d / "vdm_mm.nii.gz", ref["vdm_mm"], a.device),
               "b0_corrected": criteria.compare_b0c(d / "b0_corrected.nii.gz", ref["b0_corrected"])}
        if ref.get("fieldmap_hz"):        # Hz map is checked from the stored reference VDM (bitwise)
            make_fieldmap(ref["vdm_mm"], d / "fieldmap_hz_from_ref.nii.gz", ToolRunner())
            rec["fieldmap_hz_bitwise"] = criteria.bitwise(d / "fieldmap_hz_from_ref.nii.gz", ref["fieldmap_hz"])
        report["cases"].append(rec)
        print(case["id"], "VDM", rec["vdm_mm"]["pass"], "b0c", rec["b0_corrected"]["pass"],
              "Hz", rec.get("fieldmap_hz_bitwise", "-"))
    (out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
