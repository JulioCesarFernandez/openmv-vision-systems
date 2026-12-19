#!/usr/bin/env python3
"""Reusable Intrinsics & Extrinsics Profile Manager for SAR-EDGE-FORGE.

Stores, validates, activates, and manages named camera intrinsics and floor
extrinsics profiles so users can reuse fixed lens parameters across sessions
and switch tripod/floor poses without re-running calibration every time.

Layout
------
  config/camera_intrinsics.json            <- active intrinsics file
  config/floor_extrinsics.json             <- active extrinsics file
  config/profiles/intrinsics/<name>.json   <- saved reusable intrinsics
  config/profiles/extrinsics/<name>.json   <- saved reusable extrinsics
  config/calibration_registry.json         <- tracks active profile names

Usage
-----
  venv/bin/python evaluation/calibration_manager.py list
  venv/bin/python evaluation/calibration_manager.py save-extrinsics desk_50cm
  venv/bin/python evaluation/calibration_manager.py use-extrinsics desk_50cm
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.firmware_builder import DEFAULT_CORE, DEFAULT_DEPLOYED, build_deployed_firmware  # noqa: E402
from evaluation.fov_config import (  # noqa: E402
    DEFAULT_EXTRINSICS_PATH,
    DEFAULT_FOV_PATH,
    DEFAULT_INTRINSICS_PATH,
    CameraIntrinsics,
    FloorExtrinsics,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROFILES_ROOT = PROJECT_ROOT / "config" / "profiles"
INTRINSICS_PROFILES_DIR = PROFILES_ROOT / "intrinsics"
EXTRINSICS_PROFILES_DIR = PROFILES_ROOT / "extrinsics"
REGISTRY_PATH = PROJECT_ROOT / "config" / "calibration_registry.json"


def sanitize_profile_name(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw.strip()).strip("._-")
    if not cleaned:
        raise ValueError("Profile name cannot be empty.")
    return cleaned


@dataclass
class ProfileSummary:
    kind: str  # "intrinsics" | "extrinsics"
    name: str
    path: Path
    summary: str
    created_at: str


class CalibrationManager:
    """Manage reusable camera intrinsics & floor extrinsics JSON profiles."""

    def __init__(
        self,
        intrinsics_path: Path = DEFAULT_INTRINSICS_PATH,
        extrinsics_path: Path = DEFAULT_EXTRINSICS_PATH,
        profiles_root: Path = PROFILES_ROOT,
        registry_path: Path = REGISTRY_PATH,
    ):
        self.intrinsics_path = Path(intrinsics_path)
        self.extrinsics_path = Path(extrinsics_path)
        self.intr_dir = Path(profiles_root) / "intrinsics"
        self.ext_dir = Path(profiles_root) / "extrinsics"
        self.registry_path = Path(registry_path)
        self.intr_dir.mkdir(parents=True, exist_ok=True)
        self.ext_dir.mkdir(parents=True, exist_ok=True)
        self.seed_defaults_if_missing()

    def _load_registry(self) -> Dict[str, Optional[str]]:
        if self.registry_path.exists():
            try:
                data = json.loads(self.registry_path.read_text())
                if isinstance(data, dict):
                    return {
                        "active_intrinsics": data.get("active_intrinsics"),
                        "active_extrinsics": data.get("active_extrinsics"),
                    }
            except Exception:
                pass
        return {"active_intrinsics": None, "active_extrinsics": None}

    def _save_registry(self, reg: Dict[str, Optional[str]]) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n")

    def seed_defaults_if_missing(self) -> None:
        """Import existing active JSON configs into named profiles once if none exist."""
        reg = self._load_registry()
        changed = False
        if self.intrinsics_path.exists() and not any(self.intr_dir.glob("*.json")):
            try:
                cfg = CameraIntrinsics.load(self.intrinsics_path)
                dst = self.intr_dir / f"openmv_h7_{cfg.rotate_mode}_default.json"
                cfg.save(dst)
                reg["active_intrinsics"] = dst.stem
                changed = True
            except Exception:
                pass
        if self.extrinsics_path.exists() and not any(self.ext_dir.glob("*.json")):
            try:
                ext = FloorExtrinsics.load(self.extrinsics_path)
                h_tag = f"{int(round(ext.camera_height_cm))}cm" if ext.camera_height_cm else "floor"
                dst = self.ext_dir / f"tripod_{h_tag}_default.json"
                ext.save(dst)
                reg["active_extrinsics"] = dst.stem
                changed = True
            except Exception:
                pass
        if changed:
            self._save_registry(reg)

    def active_names(self) -> Dict[str, Optional[str]]:
        return self._load_registry()

    def list_intrinsics(self) -> List[ProfileSummary]:
        items: List[ProfileSummary] = []
        for p in sorted(self.intr_dir.glob("*.json")):
            try:
                c = CameraIntrinsics.load(p)
                fx = c.camera_matrix[0][0]
                fy = c.camera_matrix[1][1]
                summary = (
                    f"{c.camera_w}x{c.camera_h} ({c.rotate_mode}) | "
                    f"fx={fx:.1f} fy={fy:.1f} | RMS={c.reprojection_rms_px:.3f}px ({c.num_views}v)"
                )
                items.append(ProfileSummary("intrinsics", p.stem, p, summary, c.created_at))
            except Exception:
                continue
        return items

    def list_extrinsics(self) -> List[ProfileSummary]:
        items: List[ProfileSummary] = []
        for p in sorted(self.ext_dir.glob("*.json")):
            try:
                e = FloorExtrinsics.load(p)
                h_txt = f"{e.camera_height_cm:.1f}cm" if e.camera_height_cm is not None else "?"
                t_txt = f"{e.camera_tilt_deg:.1f}deg" if e.camera_tilt_deg is not None else "?"
                summary = (
                    f"floor={e.floor_w_cm:.1f}x{e.floor_h_cm:.1f}cm | "
                    f"h={h_txt} tilt={t_txt} | RMS={e.reprojection_rms_cm:.3f}cm"
                )
                items.append(ProfileSummary("extrinsics", p.stem, p, summary, e.created_at))
            except Exception:
                continue
        return items

    def active_intrinsics_status(self) -> str:
        if not self.intrinsics_path.exists():
            return "NO CALIBRADA (Opcional - usara focal OV5640 nominal)"
        c = CameraIntrinsics.load(self.intrinsics_path)
        name = self._load_registry().get("active_intrinsics") or "custom"
        fx = c.camera_matrix[0][0]
        return f"[{name}] {c.camera_w}x{c.camera_h} {c.rotate_mode} | fx={fx:.1f} | RMS={c.reprojection_rms_px:.3f}px"

    def active_extrinsics_status(self) -> str:
        if not self.extrinsics_path.exists():
            return "NO CALIBRADA (Requerida para coordenadas metricas en cm)"
        e = FloorExtrinsics.load(self.extrinsics_path)
        name = self._load_registry().get("active_extrinsics") or "custom"
        h_txt = f"{e.camera_height_cm:.1f}cm" if e.camera_height_cm is not None else "?"
        return f"[{name}] {e.floor_w_cm:.1f}x{e.floor_h_cm:.1f}cm | h={h_txt} | RMS={e.reprojection_rms_cm:.3f}cm"

    def save_intrinsics_profile(self, name: str, src_path: Optional[Path] = None, activate: bool = True) -> Path:
        clean = sanitize_profile_name(name)
        src = Path(src_path) if src_path else self.intrinsics_path
        if not src.exists():
            raise FileNotFoundError(f"Active intrinsics file not found: {src}")
        cfg = CameraIntrinsics.load(src)
        dst = self.intr_dir / f"{clean}.json"
        cfg.save(dst)
        if activate:
            cfg.save(self.intrinsics_path)
            reg = self._load_registry()
            reg["active_intrinsics"] = clean
            self._save_registry(reg)
        return dst

    def save_extrinsics_profile(self, name: str, src_path: Optional[Path] = None, activate: bool = True) -> Path:
        clean = sanitize_profile_name(name)
        src = Path(src_path) if src_path else self.extrinsics_path
        if not src.exists():
            raise FileNotFoundError(f"Active extrinsics file not found: {src}")
        ext = FloorExtrinsics.load(src)
        dst = self.ext_dir / f"{clean}.json"
        ext.save(dst)
        if activate:
            ext.save(self.extrinsics_path)
            reg = self._load_registry()
            reg["active_extrinsics"] = clean
            self._save_registry(reg)
        return dst

    def activate_intrinsics_profile(
        self, name: str, rebuild_firmware: bool = True, core_path: Path = DEFAULT_CORE, output_path: Path = DEFAULT_DEPLOYED
    ) -> CameraIntrinsics:
        clean = sanitize_profile_name(name)
        src = self.intr_dir / f"{clean}.json"
        if not src.exists():
            raise FileNotFoundError(f"Intrinsics profile not found: {src}")
        cfg = CameraIntrinsics.load(src)
        cfg.save(self.intrinsics_path)
        reg = self._load_registry()
        reg["active_intrinsics"] = clean
        self._save_registry(reg)
        if rebuild_firmware and core_path.exists():
            build_deployed_firmware(
                intrinsics_path=self.intrinsics_path,
                extrinsics_path=self.extrinsics_path,
                fov_path=DEFAULT_FOV_PATH,
                core_path=core_path,
                output_path=output_path,
            )
        return cfg

    def activate_extrinsics_profile(
        self, name: str, rebuild_firmware: bool = True, core_path: Path = DEFAULT_CORE, output_path: Path = DEFAULT_DEPLOYED
    ) -> FloorExtrinsics:
        clean = sanitize_profile_name(name)
        src = self.ext_dir / f"{clean}.json"
        if not src.exists():
            raise FileNotFoundError(f"Extrinsics profile not found: {src}")
        ext = FloorExtrinsics.load(src)
        ext.save(self.extrinsics_path)
        reg = self._load_registry()
        reg["active_extrinsics"] = clean
        self._save_registry(reg)
        if rebuild_firmware and core_path.exists():
            build_deployed_firmware(
                intrinsics_path=self.intrinsics_path,
                extrinsics_path=self.extrinsics_path,
                fov_path=DEFAULT_FOV_PATH,
                core_path=core_path,
                output_path=output_path,
            )
        return ext

    def clear_active_intrinsics(self, rebuild_firmware: bool = True) -> None:
        """Remove active intrinsics so extrinsics & firmware use nominal fallback."""
        if self.intrinsics_path.exists():
            self.intrinsics_path.unlink()
        reg = self._load_registry()
        reg["active_intrinsics"] = None
        self._save_registry(reg)
        if rebuild_firmware and DEFAULT_CORE.exists():
            build_deployed_firmware(
                intrinsics_path=self.intrinsics_path,
                extrinsics_path=self.extrinsics_path,
                fov_path=DEFAULT_FOV_PATH,
                core_path=DEFAULT_CORE,
                output_path=DEFAULT_DEPLOYED,
            )

    def delete_profile(self, kind: str, name: str) -> None:
        clean = sanitize_profile_name(name)
        folder = self.intr_dir if kind == "intrinsics" else self.ext_dir
        target = folder / f"{clean}.json"
        if target.exists():
            target.unlink()
        reg = self._load_registry()
        key = "active_intrinsics" if kind == "intrinsics" else "active_extrinsics"
        if reg.get(key) == clean:
            reg[key] = None
            self._save_registry(reg)


def main() -> int:
    ap = argparse.ArgumentParser(description="Manage reusable intrinsics & extrinsics profiles.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="List saved profiles and active configuration")
    p_si = sub.add_parser("save-intrinsics", help="Save active intrinsics as named profile")
    p_si.add_argument("name")
    p_se = sub.add_parser("save-extrinsics", help="Save active extrinsics as named profile")
    p_se.add_argument("name")
    p_ui = sub.add_parser("use-intrinsics", help="Activate saved intrinsics profile & rebuild firmware")
    p_ui.add_argument("name")
    p_ue = sub.add_parser("use-extrinsics", help="Activate saved extrinsics profile & rebuild firmware")
    p_ue.add_argument("name")
    args = ap.parse_args()

    mgr = CalibrationManager()
    if args.cmd == "list":
        print("Active Intrinsics:", mgr.active_intrinsics_status())
        print("Active Extrinsics:", mgr.active_extrinsics_status())
        print("\nSaved Intrinsics Profiles:")
        for p in mgr.list_intrinsics():
            print(f"  - {p.name}: {p.summary}")
        print("\nSaved Extrinsics Profiles:")
        for p in mgr.list_extrinsics():
            print(f"  - {p.name}: {p.summary}")
    elif args.cmd == "save-intrinsics":
        dst = mgr.save_intrinsics_profile(args.name)
        print(f"Saved intrinsics profile -> {dst}")
    elif args.cmd == "save-extrinsics":
        dst = mgr.save_extrinsics_profile(args.name)
        print(f"Saved extrinsics profile -> {dst}")
    elif args.cmd == "use-intrinsics":
        mgr.activate_intrinsics_profile(args.name)
        print(f"Activated intrinsics '{args.name}' and rebuilt firmware.")
    elif args.cmd == "use-extrinsics":
        mgr.activate_extrinsics_profile(args.name)
        print(f"Activated extrinsics '{args.name}' and rebuilt firmware.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
