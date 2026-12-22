"""Discovery and execution of the external neuroimaging tools (FSL, FreeSurfer, FastSurfer)."""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path

VALIDATED = {
    "fsl": "6.0.7.22",
    "fastsurfer": "2.2.0+9f37d02",
}

FASTSURFER_FLAGS = ["--parallel", "--3T", "--seg_only"]       # as in the study


class ToolError(RuntimeError):
    pass


class ToolRunner:
    """Runs external commands, records them, and fails loudly on errors."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.history: list[str] = []
        self.extra_env: dict[str, str] = {}

    # -- discovery -----------------------------------------------------------------
    def tool(self, name: str) -> str:
        if name in ("flirt", "fslmaths", "fslroi") and os.environ.get("FSLDIR"):
            p = Path(os.environ["FSLDIR"]) / "bin" / name
            if p.is_file():
                return str(p)
        p = shutil.which(name)
        if p:
            return p
        hint = {"flirt": "FSL", "fslmaths": "FSL", "fslroi": "FSL",
                "mri_convert": "FreeSurfer (mri_convert)"}.get(name, name)
        raise ToolError(f"Required tool '{name}' not found. Install {hint} and make it available "
                        "on PATH (see `vdmnet check-env`).")

    def env(self) -> dict:
        env = dict(os.environ)
        env["FSLOUTPUTTYPE"] = "NIFTI_GZ"
        env.update(self.extra_env)
        return env

    # -- execution -----------------------------------------------------------------
    def run(self, cmd: list[str], cwd=None) -> subprocess.CompletedProcess:
        line = " ".join(shlex.quote(str(c)) for c in cmd)
        self.history.append(line)
        if self.verbose:
            print("  $", line, flush=True)
        proc = subprocess.run([str(c) for c in cmd], cwd=cwd, env=self.env(),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if proc.returncode != 0:
            tail = "\n".join(proc.stdout.strip().splitlines()[-20:])
            raise ToolError(f"Command failed (exit {proc.returncode}):\n  {line}\n{tail}")
        return proc


def fsl_version() -> str | None:
    fsldir = os.environ.get("FSLDIR")
    if fsldir:
        f = Path(fsldir) / "etc" / "fslversion"
        if f.is_file():
            return f.read_text().strip().split(":")[0]
    return None


def mri_convert_version(runner: ToolRunner | None = None) -> str | None:
    exe = shutil.which("mri_convert")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, timeout=60).stdout.strip()
        lines = [ln.strip() for ln in out.splitlines() if "freesurfer" in ln.lower()]
        return lines[-1] if lines else (out.splitlines()[-1].strip() if out else "unknown")
    except Exception:                                    # pragma: no cover
        return "unknown"


def fastsurfer_launcher() -> dict | None:
    """How FastSurfer will be started: an Apptainer/Singularity image or a native installation."""
    sif = os.environ.get("VDMNET_FASTSURFER_SIF")
    if sif:
        exe = shutil.which("apptainer") or shutil.which("singularity")
        return {"mode": "container", "image": sif, "exe": exe}
    home = os.environ.get("FASTSURFER_HOME")
    if home and (Path(home) / "run_fastsurfer.sh").is_file():
        return {"mode": "native", "script": str(Path(home) / "run_fastsurfer.sh")}
    p = shutil.which("run_fastsurfer.sh")
    if p:
        return {"mode": "native", "script": p}
    return None


def fastsurfer_command(t1: Path, sd: Path, sid: str, license_file: Path) -> list[str]:
    """``run_fastsurfer.sh --sid --sd --t1 --fs_license --parallel --3T --seg_only``."""
    launcher = fastsurfer_launcher()
    if launcher is None:
        raise ToolError("FastSurfer not found. Set FASTSURFER_HOME (native installation), put "
                        "run_fastsurfer.sh on PATH, or set VDMNET_FASTSURFER_SIF to a FastSurfer "
                        f"{VALIDATED['fastsurfer']} Apptainer image.")
    if launcher["mode"] == "container":
        if not launcher["exe"]:
            raise ToolError("VDMNET_FASTSURFER_SIF is set but apptainer/singularity is not on PATH.")
        cmd = [launcher["exe"], "exec"]
        if shutil.which("nvidia-smi"):
            cmd.append("--nv")
        cmd += ["--no-home",
                "--bind", f"{t1.parent}:/input", "--bind", f"{sd}:/output",
                "--bind", f"{license_file}:/fs_license",
                launcher["image"], "bash", "/fastsurfer/run_fastsurfer.sh",
                "--sid", sid, "--sd", "/output", "--t1", f"/input/{t1.name}",
                "--fs_license", "/fs_license"] + FASTSURFER_FLAGS
        return cmd
    return [launcher["script"], "--sid", sid, "--sd", str(sd), "--t1", str(t1),
            "--fs_license", str(license_file)] + FASTSURFER_FLAGS


def fastsurfer_version_from_output(subject_dir: Path) -> str | None:
    """FastSurfer writes its version on line 3 of ``scripts/build.log``."""
    f = Path(subject_dir) / "scripts" / "build.log"
    if not f.is_file():
        return None
    lines = f.read_text(errors="replace").splitlines()
    return lines[2].strip() if len(lines) >= 3 else None
