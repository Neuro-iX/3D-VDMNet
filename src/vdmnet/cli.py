"""Command-line interface."""
from __future__ import annotations

import sys

import click

from ._version import __version__

B0_HELP = ("Distorted b0 (3D NIfTI) showing the stretching distortion, selected visually; phase "
           "encoding along the second voxel axis (BIDS 'j'), LAS or RAS voxel order.")
T1_HELP = "T1-weighted image of the same subject (3D NIfTI)."
DIL_HELP = ("Number of fslmaths -dilM passes applied to the FastSurfer brain mask. Required; "
            "choose it by inspecting the masks in FSLeyes.")


def _fail(e: Exception):
    click.echo(f"Error: {e}", err=True)
    sys.exit(1)


def _common_pre(f):
    f = click.option("--fs-license", type=click.Path(dir_okay=False),
                     help="FreeSurfer licence file (default: $FS_LICENSE).")(f)
    f = click.option("--out", "out_dir", required=True, type=click.Path(file_okay=False),
                     help="Output directory.")(f)
    f = click.option("--mask-dilation", required=True, type=click.IntRange(min=1), help=DIL_HELP)(f)
    f = click.option("--t1", required=True, type=click.Path(exists=True, dir_okay=False), help=T1_HELP)(f)
    f = click.option("--b0", required=True, type=click.Path(exists=True, dir_okay=False), help=B0_HELP)(f)
    return f


def _common_infer(f):
    f = click.option("--fieldmap", is_flag=True,
                     help="Also write the field map in Hz derived from the VDM, for FSL EDDY "
                          "(requires FSL).")(f)
    f = click.option("--deterministic", is_flag=True,
                     help="Use deterministic GPU algorithms: repeated runs give identical results, "
                          "which may differ slightly from the default algorithms.")(f)
    f = click.option("--weights", type=click.Path(exists=True, dir_okay=False),
                     help="Checkpoint file (verified by SHA-256).")(f)
    f = click.option("--device", type=click.Choice(["auto", "cuda", "cpu"]), default="auto",
                     show_default=True,
                     help="Device for 3D-VDMNet inference. FastSurfer selects its execution "
                          "device independently.")(f)
    return f


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="vdmnet")
def main():
    """3D-VDMNet: distortion correction of a b0 acquired with one phase-encoding direction.

    The network predicts a voxel displacement map (VDM, mm), from which the corrected b0 is
    computed. With --fieldmap, a field map in Hz for FSL EDDY is also written.
    """


@main.command()
@_common_pre
@_common_infer
@click.option("-v", "--verbose", is_flag=True, help="Print the external commands.")
def predict(b0, t1, mask_dilation, out_dir, fs_license, device, weights,
            deterministic, fieldmap, verbose):
    """Preprocess, predict the VDM and correct the b0."""
    from .pipeline import predict as _predict
    try:
        r = _predict(b0, t1, mask_dilation, out_dir, fs_license=fs_license,
                     device=device, weights=weights,
                     deterministic=deterministic, fieldmap=fieldmap, verbose=verbose)
    except Exception as e:                                              # noqa: BLE001
        _fail(e)
    _summary(r)


@main.command()
@_common_pre
@click.option("-v", "--verbose", is_flag=True, help="Print the external commands.")
def preprocess(b0, t1, mask_dilation, out_dir, fs_license, verbose):
    """Preprocessing only; check the masks in FSLeyes before `vdmnet infer`."""
    from .pipeline import preprocess as _preprocess
    try:
        r = _preprocess(b0, t1, mask_dilation, out_dir, fs_license=fs_license,
                        verbose=verbose)
    except Exception as e:                                              # noqa: BLE001
        _fail(e)
    click.echo(f"Preprocessing written to {r.out_dir}")
    if r.reused_stages:
        click.echo(f"  reused: {', '.join(r.reused_stages)}")
    if r.computed_stages:
        click.echo(f"  computed: {', '.join(r.computed_stages)}")
    for w in r.manifest.get("warnings", []):
        click.echo(f"  warning: {w}", err=True)
    click.echo(f"FSLeyes command for checking the masks: {r.out_dir / 'qc' / 'fsleyes_command.txt'}")


@main.command()
@click.option("--preproc", "preproc_dir", required=True, type=click.Path(exists=True, file_okay=False),
              help="Directory written by `vdmnet preprocess`.")
@click.option("--out", "out_dir", required=True, type=click.Path(file_okay=False),
              help="Output directory.")
@_common_infer
@click.option("-v", "--verbose", is_flag=True, help="Print the external commands.")
def infer(preproc_dir, out_dir, device, weights, deterministic, fieldmap, verbose):
    """Predict the VDM and correct the b0 from a `vdmnet preprocess` directory."""
    from .pipeline import infer as _infer
    try:
        r = _infer(preproc_dir, out_dir, device=device, weights=weights,
                   deterministic=deterministic, fieldmap=fieldmap, verbose=verbose)
    except Exception as e:                                              # noqa: BLE001
        _fail(e)
    _summary(r)


def _summary(r):
    click.echo(f"VDM (network output): {r.vdm_mm}")
    click.echo(f"Corrected b0:         {r.b0_corrected}")
    if r.fieldmap_hz:
        click.echo(f"Field map (Hz):       {r.fieldmap_hz}")
    click.echo(f"Run record:           {r.out_dir / 'vdmnet_run.json'}")
    for w in r.run_record.get("warnings", []):
        click.echo(f"  warning: {w}", err=True)


@main.command("check-env")
def check_env():
    """Check Python packages, FSL, FreeSurfer, FastSurfer, reference grid and checkpoint."""
    from .env import report
    text, ok = report()
    click.echo(text)
    sys.exit(0 if ok else 1)


@main.command("download-model")
@click.option("--url", help="Download URL of checkpoints.zip or best_model.pth (verified by SHA-256).")
@click.option("--from-file", type=click.Path(exists=True, dir_okay=False),
              help="Local copy of checkpoints.zip or best_model.pth (verified by SHA-256).")
@click.option("--dest", type=click.Path(file_okay=False),
              help="Target directory (default: the user cache).")
def download_model(url, from_file, dest):
    """Store the checkpoint in the user cache after SHA-256 verification."""
    from .weights import install_checkpoint
    try:
        p = install_checkpoint(url=url, from_file=from_file, dest=dest)
    except Exception as e:                                              # noqa: BLE001
        _fail(e)
    click.echo(f"Checkpoint verified and stored at {p}")


if __name__ == "__main__":                                              # pragma: no cover
    main()
