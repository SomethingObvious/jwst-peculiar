"""Run cloud Engine 2 OmniSpectra pretraining and frozen E1 SigLIP alignment."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import sys
import tarfile
from typing import Any, cast

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from jwst_peculiar.tierb.backbone import (
    BACKBONE_PRESETS,
    JWSTFoundationBackbone,
    PackedBandInputs,
)
from jwst_peculiar.tierb.cloud import scheduled_lr, stream_shards_fifo
from jwst_peculiar.tierb.harmonize import chord_from_arcsec, sky_xyz
from jwst_peculiar.tierb.harvest import collate_packed, unpack_sample_dict
from jwst_peculiar.tierb.spectral import (
    SIGLIP_INIT_BIAS,
    SIGLIP_INIT_LOG_TEMP,
    SPECTRAL_PRESETS,
    FrozenInlineSpectralReadout,
    OmniSpectraEncoder,
    ipsw_siglip_loss,
)

MAX_SPEC_LEN = 512
MATCH_RADIUS_ARCSEC = 0.35
MASK_DROP_PROB = 0.35
GRADE_HIGH = 3
MIN_CONTRASTIVE_ROWS = 2


@dataclass(frozen=True)
class SpecRecord:
    """Hold a loaded 1D NIRSpec spectrum record for training and gallery indexing."""

    lam_um: np.ndarray[Any, np.dtype[np.float32]]
    flux: np.ndarray[Any, np.dtype[np.float32]]
    ivar: np.ndarray[Any, np.dtype[np.float32]]
    res_r: np.ndarray[Any, np.dtype[np.float32]]
    ra_deg: float
    dec_deg: float
    sn50: float
    z_spec: float
    grade: int
    spec_id: str


def _parse_spec_npz(raw: bytes) -> SpecRecord:
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return SpecRecord(
            lam_um=np.asarray(z["lam_um"], dtype=np.float32)[:MAX_SPEC_LEN],
            flux=np.asarray(z["flux"], dtype=np.float32)[:MAX_SPEC_LEN],
            ivar=np.asarray(z["ivar"], dtype=np.float32)[:MAX_SPEC_LEN],
            res_r=np.asarray(z["res_r"], dtype=np.float32)[:MAX_SPEC_LEN],
            ra_deg=float(z["ra_deg"]),
            dec_deg=float(z["dec_deg"]),
            sn50=float(z["sn50"]),
            z_spec=float(z["z_spec"]),
            grade=int(z["grade"]),
            spec_id=str(z["spec_id"]),
        )


def load_nirspec_records(
    manifest_path: Path,
    *,
    fifo_dir: Path,
    split: str = "train",
    max_records: int = 40000,
) -> list[SpecRecord]:
    """Load NIRSpec 1D spectrum records from a tar shard manifest."""
    urls: list[str] = list(
        json.loads(manifest_path.read_text(encoding="utf-8")).get(split, [])
    )
    pairs = [(f"{split}_{i:04d}.tar", u) for i, u in enumerate(urls)]
    records: list[SpecRecord] = []
    for tar_path in stream_shards_fifo(pairs, fifo_dir=fifo_dir, max_slots=4):
        with tarfile.open(tar_path, "r") as tf:
            for member in tf.getmembers():
                if not member.name.endswith(".npz"):
                    continue
                fh = tf.extractfile(member)
                if fh is not None:
                    records.append(_parse_spec_npz(fh.read()))
                    if len(records) >= max_records:
                        return records
    return records


def collate_spec_batch(
    records: list[SpecRecord], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length 1D spectra into contiguous (B, L) tensors."""
    bsz = len(records)
    max_len = max((len(r.lam_um) for r in records), default=16)
    flux = np.zeros((bsz, max_len), dtype=np.float32)
    ivar = np.zeros((bsz, max_len), dtype=np.float32)
    lam = np.ones((bsz, max_len), dtype=np.float32)
    res_r = np.full((bsz, max_len), 100.0, dtype=np.float32)
    for i, r in enumerate(records):
        ln = len(r.lam_um)
        flux[i, :ln], ivar[i, :ln] = r.flux, r.ivar
        lam[i, :ln], res_r[i, :ln] = r.lam_um, r.res_r
    return (
        torch.from_numpy(flux).to(device),
        torch.from_numpy(ivar).to(device),
        torch.from_numpy(lam).to(device),
        torch.from_numpy(res_r).to(device),
    )


def _mask_ivar_view(ivar: torch.Tensor, drop_prob: float) -> torch.Tensor:
    keep = torch.rand_like(ivar) >= drop_prob
    row_ok = (keep & (ivar > 0.0)).any(dim=1, keepdim=True)
    return torch.where(row_ok & keep, ivar, torch.where(row_ok, 0.0, ivar))


def _pretrain_step(
    enc: OmniSpectraEncoder,
    head: tuple[nn.Parameter, nn.Parameter, torch.optim.Optimizer],
    *,
    batch: list[SpecRecord],
    dev: torch.device,
) -> float:
    log_temp, bias, opt = head
    flux, ivar, lam, res_r = collate_spec_batch(batch, dev)
    use_bf16 = dev.type == "cuda" and bool(torch.cuda.is_bf16_supported())
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(
        device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16
    ):
        z_a = enc(flux, _mask_ivar_view(ivar, MASK_DROP_PROB), lam_um=lam, res_r=res_r)
        z_b = enc(flux, _mask_ivar_view(ivar, MASK_DROP_PROB), lam_um=lam, res_r=res_r)
        loss = ipsw_siglip_loss(z_a, z_b, log_temp=log_temp, bias=bias)
    loss.backward()  # type: ignore[no-untyped-call]
    torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
    opt.step()
    return float(loss.detach())


def pretrain_omnispectra(
    records: list[SpecRecord],
    *,
    preset: str = "omni_12m",
    steps: int = 1200,
    batch_size: int = 64,
    device: torch.device | None = None,
) -> tuple[OmniSpectraEncoder, float]:
    """Run self-supervised multi-view masked contrastive pretraining for OmniSpectra."""
    dev = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    enc = OmniSpectraEncoder(SPECTRAL_PRESETS[preset]).to(dev)
    if steps <= 0 or len(records) < MIN_CONTRASTIVE_ROWS:
        return enc, 0.0
    log_temp = nn.Parameter(torch.tensor(SIGLIP_INIT_LOG_TEMP, device=dev))
    bias = nn.Parameter(torch.tensor(SIGLIP_INIT_BIAS, device=dev))
    opt = torch.optim.AdamW(
        [*enc.parameters(), log_temp, bias], lr=3e-4, weight_decay=0.02
    )
    rng = np.random.default_rng(42)
    last_loss = 0.0
    for step in range(steps):
        lr_val = scheduled_lr(step, steps, 3e-4)
        for grp in opt.param_groups:
            grp["lr"] = lr_val
        pick = rng.choice(
            len(records), size=min(batch_size, len(records)), replace=False
        )
        last_loss = _pretrain_step(
            enc,
            (log_temp, bias, opt),
            batch=[records[int(i)] for i in pick],
            dev=dev,
        )
        if (step + 1) in {1, steps} or (step + 1) % 100 == 0:
            sys.stdout.write(
                f"[e2a] step={step + 1}/{steps} loss={last_loss:.4f} lr={lr_val:.2e}\n"
            )
            sys.stdout.flush()
    return enc, last_loss


def _match_tar_members(
    tar_path: Path,
    tree: Any,  # noqa: ANN401 The scipy cKDTree generic differs across stubs.
    *,
    chord: float,
    limit: int,
) -> list[tuple[bytes, int]]:
    hits: list[tuple[bytes, int]] = []
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            if not member.name.endswith(".npz"):
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            raw = fh.read()
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                xyz = sky_xyz(
                    np.array([float(z["ra_deg"])], dtype=np.float64),
                    np.array([float(z["dec_deg"])], dtype=np.float64),
                )[0]
            dist, idx = tree.query(xyz, k=1)
            if float(dist) <= chord:
                hits.append((raw, int(idx)))
                if len(hits) >= limit:
                    break
    return hits


def match_image_spec_pairs(
    img_manifest: Path,
    records: list[SpecRecord],
    *,
    fifo_dir: Path,
    split: str = "train",
    max_pairs: int = 12000,
) -> list[tuple[bytes, int]]:
    """Cross-match JWST cutout shards against NIRSpec records within 0.35 arcsec."""
    if not records:
        return []
    tree = cKDTree(
        sky_xyz(
            np.array([r.ra_deg for r in records], dtype=np.float64),
            np.array([r.dec_deg for r in records], dtype=np.float64),
        )
    )
    chord = chord_from_arcsec(MATCH_RADIUS_ARCSEC)
    urls: list[str] = list(
        json.loads(img_manifest.read_text(encoding="utf-8")).get(split, [])
    )
    pairs = [(f"{split}_{i:04d}.tar", u) for i, u in enumerate(urls)]
    matched: list[tuple[bytes, int]] = []
    for tar_path in stream_shards_fifo(pairs, fifo_dir=fifo_dir, max_slots=4):
        rem = max_pairs - len(matched)
        if rem <= 0:
            break
        matched.extend(_match_tar_members(tar_path, tree, chord=chord, limit=rem))
    return matched


def _move_packed_e2(packed: PackedBandInputs, dev: torch.device) -> PackedBandInputs:
    return PackedBandInputs(
        flux_ref=packed.flux_ref.to(dev),
        wht_cal=packed.wht_cal.to(dev),
        m_opt=packed.m_opt.to(dev),
        batch_idx=packed.batch_idx.to(dev),
        stream_id=packed.stream_id.to(dev),
        band_slot=packed.band_slot.to(dev),
        batch_size=packed.batch_size,
    )


def _align_forward(
    models: tuple[
        JWSTFoundationBackbone, OmniSpectraEncoder, FrozenInlineSpectralReadout
    ],
    batch_data: tuple[list[dict[str, torch.Tensor]], list[SpecRecord]],
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    backbone, omni, readout = models
    packed = _move_packed_e2(collate_packed(batch_data[0]), dev)
    sp = collate_spec_batch(batch_data[1], dev)
    weights = torch.tensor(
        [2.0 if s.grade >= GRADE_HIGH else 1.0 for s in batch_data[1]], device=dev
    )
    with torch.no_grad():
        _, r_dict, pad_valid = backbone.forward_tokens(
            packed, spatial_mask=None, return_readouts=True
        )
    z_img = readout([r_dict[k] for k in backbone.cfg.readout_layers], pad_valid)
    z_spec = omni(sp[0], sp[1], lam_um=sp[2], res_r=sp[3])
    return z_img, z_spec, weights


def _align_step(
    models: tuple[
        JWSTFoundationBackbone, OmniSpectraEncoder, FrozenInlineSpectralReadout
    ],
    opt_state: tuple[nn.Parameter, nn.Parameter, torch.optim.Optimizer],
    *,
    batch_data: tuple[list[dict[str, torch.Tensor]], list[SpecRecord]],
    dev: torch.device,
) -> float:
    log_temp, bias, opt = opt_state
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(
        device_type=dev.type,
        dtype=torch.bfloat16,
        enabled=(dev.type == "cuda" and bool(torch.cuda.is_bf16_supported())),
    ):
        z_img, z_spec, weights = _align_forward(models, batch_data, dev)
        loss = ipsw_siglip_loss(
            z_img, z_spec, sample_weights=weights, log_temp=log_temp, bias=bias
        )
    loss.backward()  # type: ignore[no-untyped-call]
    torch.nn.utils.clip_grad_norm_(
        [*models[2].parameters(), *models[1].parameters()], 1.0
    )
    opt.step()
    return float(loss.detach())


def align_frozen_readout(
    backbone: JWSTFoundationBackbone,
    omni: OmniSpectraEncoder,
    *,
    pairs: list[tuple[bytes, int]],
    records: list[SpecRecord],
    steps: int = 800,
) -> tuple[FrozenInlineSpectralReadout, dict[str, float]]:
    """Train the 100% frozen Engine 1 inline spectral readout with IPSW SigLIP."""
    dev = next(backbone.parameters()).device
    backbone.eval().requires_grad_(requires_grad=False)
    readout = FrozenInlineSpectralReadout(
        backbone.cfg.embed_dim,
        out_dim=omni.cfg.out_dim,
        num_layers=len(backbone.cfg.readout_layers),
    ).to(dev)
    if len(pairs) < MIN_CONTRASTIVE_ROWS:
        return readout, {"pairs": float(len(pairs)), "last_loss": 0.0}
    log_temp = nn.Parameter(torch.tensor(SIGLIP_INIT_LOG_TEMP, device=dev))
    bias = nn.Parameter(torch.tensor(SIGLIP_INIT_BIAS, device=dev))
    opt = torch.optim.AdamW(
        [
            {"params": readout.parameters(), "lr": 3e-4},
            {"params": omni.parameters(), "lr": 1e-4},
            {"params": [log_temp, bias], "lr": 3e-4},
        ],
        weight_decay=0.02,
    )
    rng = np.random.default_rng(7)
    last_loss = 0.0
    for step in range(steps):
        pick = rng.choice(len(pairs), size=min(32, len(pairs)), replace=False)
        img_s = [
            unpack_sample_dict(pairs[int(i)][0], d4_k=int(rng.integers(0, 8)))
            for i in pick
        ]
        spec_s = [records[pairs[int(i)][1]] for i in pick]
        last_loss = _align_step(
            (backbone, omni, readout),
            (log_temp, bias, opt),
            batch_data=(img_s, spec_s),
            dev=dev,
        )
        if (step + 1) in {1, steps} or (step + 1) % 100 == 0:
            sys.stdout.write(f"[e2b] step={step + 1}/{steps} loss={last_loss:.4f}\n")
            sys.stdout.flush()
    return readout, {"pairs": float(len(pairs)), "last_loss": last_loss}


@torch.no_grad()
def encode_nirspec_gallery(
    omni: OmniSpectraEncoder, records: list[SpecRecord], *, batch_size: int = 128
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Encode all reference NIRSpec spectra into unit-normalised float32 embeddings."""
    dev = next(omni.parameters()).device
    omni.eval()
    chunks: list[np.ndarray[Any, np.dtype[np.float32]]] = []
    for start in range(0, len(records), batch_size):
        sub = records[start : start + batch_size]
        flux, ivar, lam, res_r = collate_spec_batch(sub, dev)
        z = omni(flux, ivar, lam_um=lam, res_r=res_r).float().cpu().numpy()
        chunks.append(np.asarray(z, dtype=np.float32))
    return (
        np.concatenate(chunks, axis=0)
        if chunks
        else np.zeros((0, omni.cfg.out_dim), dtype=np.float32)
    )


def _load_frozen_backbone(
    preset: str, ckpt_path: Path, dev: torch.device
) -> JWSTFoundationBackbone:
    model = JWSTFoundationBackbone(BACKBONE_PRESETS[preset]).to(dev)
    if ckpt_path.suffix == ".safetensors":
        from safetensors.torch import load_file  # noqa: PLC0415 Import is optional.

        model.load_state_dict(load_file(str(ckpt_path), device="cpu"), strict=False)
    else:
        st = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = cast("dict[str, torch.Tensor]", st.get("student", st))
        model.load_state_dict(sd, strict=False)
    return model.eval().requires_grad_(requires_grad=False)


def _save_and_upload_e2(
    work_dir: Path,
    payload: dict[str, Any],
    *,
    records: list[SpecRecord],
    z_gal: np.ndarray[Any, np.dtype[np.float32]],
    hf_repo: str | None,
) -> None:
    ckpt_dst = work_dir / "engine2_omni_readout.pt"
    gal_dst = work_dir / "nirspec_gallery.npz"
    torch.save(payload, ckpt_dst)
    np.savez_compressed(
        gal_dst,
        z_spec=z_gal,
        ra_deg=np.array([r.ra_deg for r in records], dtype=np.float64),
        dec_deg=np.array([r.dec_deg for r in records], dtype=np.float64),
        sn50=np.array([r.sn50 for r in records], dtype=np.float32),
        z_spec_val=np.array([r.z_spec for r in records], dtype=np.float32),
        grade=np.array([r.grade for r in records], dtype=np.int32),
        spec_id=np.array([r.spec_id for r in records]),
    )
    if hf_repo:
        from huggingface_hub import HfApi  # noqa: PLC0415 huggingface_hub is optional.

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        for fpath in (ckpt_dst, gal_dst):
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=fpath.name,
                repo_id=hf_repo,
                repo_type="model",
            )


def _parse_e2_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m jwst_peculiar.tierb.stage_e2")
    p.add_argument(
        "--backbone-preset", choices=tuple(BACKBONE_PRESETS), default="vit_l_plus"
    )
    p.add_argument(
        "--spectral-preset", choices=tuple(SPECTRAL_PRESETS), default="omni_12m"
    )
    p.add_argument("--backbone-ckpt", type=Path, required=True)
    p.add_argument("--img-manifest", type=Path, required=True)
    p.add_argument("--nirspec-manifest", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, default=Path("/content/tierb_e2"))
    p.add_argument("--pretrain-steps", type=int, default=1200)
    p.add_argument("--omni-init", type=Path, default=None)
    p.add_argument("--align-steps", type=int, default=800)
    p.add_argument("--hf-repo", type=str, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI for Engine 2 OmniSpectra and frozen E1 SigLIP alignment."""
    args = _parse_e2_args(argv)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = load_nirspec_records(
        args.nirspec_manifest, fifo_dir=args.work_dir / "fifo_spec", split="train"
    )
    if args.omni_init is not None and args.omni_init.exists():
        omni = OmniSpectraEncoder(SPECTRAL_PRESETS[args.spectral_preset]).to(dev)
        raw = torch.load(args.omni_init, map_location="cpu", weights_only=False)
        omni.load_state_dict(raw.get("omni", raw) if isinstance(raw, dict) else raw)
        pre_loss = 0.0
    else:
        omni, pre_loss = pretrain_omnispectra(
            records, preset=args.spectral_preset, steps=args.pretrain_steps, device=dev
        )
    backbone = _load_frozen_backbone(args.backbone_preset, args.backbone_ckpt, dev)
    pairs = match_image_spec_pairs(
        args.img_manifest, records, fifo_dir=args.work_dir / "fifo_img", split="train"
    )
    readout, align_stats = align_frozen_readout(
        backbone, omni, pairs=pairs, records=records, steps=args.align_steps
    )
    z_gal = encode_nirspec_gallery(omni, records)
    _save_and_upload_e2(
        args.work_dir,
        {
            "spectral_preset": args.spectral_preset,
            "backbone_preset": args.backbone_preset,
            "omni": omni.state_dict(),
            "readout": readout.state_dict(),
            "pretrain_loss": pre_loss,
            "align_stats": align_stats,
        },
        records=records,
        z_gal=z_gal,
        hf_repo=args.hf_repo,
    )
    sys.stdout.write(
        json.dumps(
            {
                "records": len(records),
                "matched_pairs": len(pairs),
                "pretrain_loss": pre_loss,
                "align_stats": align_stats,
            },
            indent=2,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
