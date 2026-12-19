#!/usr/bin/env python3
"""SAR-EDGE-FORGE Standalone Desktop Studio.

Unified standalone application bringing together:
  1. Reusable Calibration Profile Manager (save, load, activate & auto-rebuild
     Intrinsics and Floor Extrinsics profiles).
  2. Calibracion Intrinseca (Opcional) -> evaluation/intrinsics_calibrator.py
  3. Calibracion Extrinseca (Movil en Suelo) -> evaluation/extrinsics_calibrator.py
  4. Physical Guided HIL (+ optional Agentic AI) -> evaluation/physical_guided_gui.py
  5. Interactive SAR + Obstacles Floor Radar -> evaluation/sar_floor_radar.py

Usage
-----
  venv/bin/python sar_edge_studio.py
  venv/bin/python sar_edge_studio.py --mock
  venv/bin/python sar_edge_studio.py --smoke-test
"""
from __future__ import annotations

import argparse
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import List, Optional

os.environ.setdefault("DISPLAY", ":0.0")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent.firmware_builder import DEFAULT_CORE, DEFAULT_DEPLOYED, build_deployed_firmware  # noqa: E402
from evaluation.calibration_manager import CalibrationManager  # noqa: E402
from evaluation.fov_config import DEFAULT_EXTRINSICS_PATH, DEFAULT_FOV_PATH, DEFAULT_INTRINSICS_PATH  # noqa: E402
from evaluation.openmv_serial import find_openmv_port  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent
PYTHON_EXE = sys.executable


class StudioController:
    """Headless-testable controller backing the SAR-EDGE-FORGE standalone GUI."""

    def __init__(self) -> None:
        self.mgr = CalibrationManager(
            intrinsics_path=DEFAULT_INTRINSICS_PATH,
            extrinsics_path=DEFAULT_EXTRINSICS_PATH,
        )

    def detect_usb_port(self) -> Optional[str]:
        return find_openmv_port()

    def build_command(
        self,
        tool: str,
        *,
        mock: bool = False,
        rotate: str = "auto",
        port: Optional[str] = None,
        ext_points: int = 5,
        hil_distractors: int = 2,
        hil_frames: int = 100,
        hil_filter: str = "none",
        hil_agentic: bool = True,
        hil_backend: str = "auto",
    ) -> List[str]:
        cmd = [PYTHON_EXE]
        rot_args = [] if rotate == "auto" else ["--rotate", rotate]
        port_args = ["--port", port] if (port and not mock) else []
        mock_args = ["--mock"] if mock else []

        if tool == "intrinsics":
            cmd += [str(PROJECT_ROOT / "evaluation" / "intrinsics_calibrator.py")]
            cmd += rot_args + port_args + mock_args
            if mock:
                cmd += ["--auto"]
        elif tool == "extrinsics":
            cmd += [str(PROJECT_ROOT / "evaluation" / "extrinsics_calibrator.py"), "--points", str(ext_points)]
            cmd += rot_args + port_args + mock_args
            if mock:
                cmd += ["--auto"]
        elif tool == "physical_hil":
            cmd += [
                str(PROJECT_ROOT / "evaluation" / "physical_guided_gui.py"),
                "--distractors", str(hil_distractors),
                "--frames", str(hil_frames),
                "--filter", hil_filter,
            ]
            if hil_agentic:
                cmd += ["--agentic", "--agent-backend", hil_backend]
            cmd += rot_args + port_args + mock_args
        elif tool == "radar":
            cmd += [str(PROJECT_ROOT / "evaluation" / "sar_floor_radar.py")]
            cmd += port_args + mock_args
        else:
            raise ValueError(f"Unknown studio tool: {tool}")
        return cmd


class SarEdgeStudioApp:
    """Tkinter standalone launcher & calibration profile workspace."""

    BG = "#14171c"
    CARD = "#1d222a"
    FG = "#eef2f6"
    MUTED = "#9aa6b5"
    ACCENT = "#2d9cdb"
    GREEN = "#27ae60"
    AMBER = "#f2994a"
    RED = "#eb5757"

    def __init__(self, mock_default: bool = False):
        import tkinter as tk
        from tkinter import messagebox, simpledialog, ttk

        self.tk = tk
        self.ttk = ttk
        self.messagebox = messagebox
        self.simpledialog = simpledialog

        self.ctrl = StudioController()
        self.root = tk.Tk()
        self.root.title("SAR-EDGE-FORGE | Standalone Calibration, HIL & Floor Radar Studio")
        self.root.geometry("980x760")
        self.root.configure(bg=self.BG)

        self._proc: Optional[subprocess.Popen] = None
        self._proc_tool: Optional[str] = None
        self._log_q: queue.Queue[str] = queue.Queue()

        self.var_mock = tk.BooleanVar(value=mock_default)
        self.var_rotate = tk.StringVar(value="auto")
        self.var_port = tk.StringVar(value="Detecting...")
        self.var_intr_status = tk.StringVar()
        self.var_ext_status = tk.StringVar()
        self.var_intr_choice = tk.StringVar()
        self.var_ext_choice = tk.StringVar()
        self.var_ext_points = tk.IntVar(value=5)
        self.var_hil_dist = tk.IntVar(value=2)
        self.var_hil_frames = tk.IntVar(value=100)
        self.var_hil_filter = tk.StringVar(value="none")
        self.var_hil_agentic = tk.BooleanVar(value=True)
        self.var_hil_backend = tk.StringVar(value="auto")
        self.var_running = tk.StringVar(value="Listo (sin subproceso activo)")

        self._build_ui()
        self.refresh_all()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._poll_logs)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        tk = self.tk
        ttk = self.ttk
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Dark.TCombobox", fieldbackground="#262c36", background="#262c36", foreground=self.FG)

        # Top header bar
        hdr = tk.Frame(self.root, bg="#0f1216", pady=10, padx=14)
        hdr.pack(fill="x")
        tk.Label(hdr, text="SAR-EDGE-FORGE STUDIO", fg=self.ACCENT, bg="#0f1216",
                 font=("TkDefaultFont", 14, "bold")).pack(side="left")
        tk.Label(hdr, text="  |  OpenMV H7 Plus Standalone", fg=self.MUTED, bg="#0f1216",
                 font=("TkDefaultFont", 10)).pack(side="left")

        hw_bar = tk.Frame(hdr, bg="#0f1216")
        hw_bar.pack(side="right")
        tk.Label(hw_bar, text="USB:", fg=self.MUTED, bg="#0f1216").pack(side="left", padx=(0, 4))
        tk.Label(hw_bar, textvariable=self.var_port, fg=self.GREEN, bg="#0f1216",
                 font=("TkDefaultFont", 10, "bold")).pack(side="left", padx=(0, 8))
        tk.Button(hw_bar, text="Refrescar", command=self.refresh_usb, bg="#262c36", fg=self.FG,
                  relief="flat", padx=8).pack(side="left", padx=4)
        tk.Checkbutton(hw_bar, text="Modo Mock (Offline)", variable=self.var_mock,
                       bg="#0f1216", fg=self.AMBER, selectcolor="#262c36",
                       activebackground="#0f1216").pack(side="left", padx=8)
        tk.Label(hw_bar, text="Montaje:", fg=self.MUTED, bg="#0f1216").pack(side="left")
        ttk.Combobox(hw_bar, textvariable=self.var_rotate, values=["auto", "ccw", "cw", "none"],
                     width=6, state="readonly").pack(side="left", padx=4)

        # Card 1: Profile Manager (Intrinsics + Extrinsics)
        prof_frame = tk.LabelFrame(
            self.root, text=" 1. Gestion de Parametros Intrinsecos y Extrinsecos (Guardar y Reutilizar) ",
            bg=self.CARD, fg=self.ACCENT, padx=12, pady=10, font=("TkDefaultFont", 10, "bold"),
        )
        prof_frame.pack(fill="x", padx=12, pady=(10, 6))

        # Intrinsics row
        r1 = tk.Frame(prof_frame, bg=self.CARD)
        r1.pack(fill="x", pady=4)
        tk.Label(r1, text="Intrinsecas (Opcional):", width=20, anchor="w", fg=self.FG, bg=self.CARD,
                 font=("TkDefaultFont", 10, "bold")).pack(side="left")
        self.lbl_intr = tk.Label(r1, textvariable=self.var_intr_status, anchor="w", fg=self.GREEN, bg=self.CARD)
        self.lbl_intr.pack(side="left", fill="x", expand=True)

        r1b = tk.Frame(prof_frame, bg=self.CARD)
        r1b.pack(fill="x", pady=(0, 8))
        tk.Label(r1b, text="Perfil guardado:", width=20, anchor="w", fg=self.MUTED, bg=self.CARD).pack(side="left")
        self.cmb_intr = ttk.Combobox(r1b, textvariable=self.var_intr_choice, width=32, state="readonly")
        self.cmb_intr.pack(side="left", padx=(0, 6))
        tk.Button(r1b, text="Reutilizar / Activar", command=self._activate_intrinsics,
                  bg=self.ACCENT, fg="white", relief="flat", padx=8).pack(side="left", padx=3)
        tk.Button(r1b, text="Guardar actual como...", command=self._save_intrinsics_as,
                  bg="#2e3644", fg=self.FG, relief="flat", padx=8).pack(side="left", padx=3)
        tk.Button(r1b, text="Omitir (Limpiar activa)", command=self._clear_intrinsics,
                  bg="#3a2f2a", fg=self.AMBER, relief="flat", padx=8).pack(side="left", padx=3)
        tk.Button(r1b, text="Borrar perfil", command=lambda: self._delete_profile("intrinsics"),
                  bg="#3b2528", fg=self.RED, relief="flat", padx=8).pack(side="left", padx=3)

        # Extrinsics row
        r2 = tk.Frame(prof_frame, bg=self.CARD)
        r2.pack(fill="x", pady=4)
        tk.Label(r2, text="Extrinsecas (Suelo cm):", width=20, anchor="w", fg=self.FG, bg=self.CARD,
                 font=("TkDefaultFont", 10, "bold")).pack(side="left")
        self.lbl_ext = tk.Label(r2, textvariable=self.var_ext_status, anchor="w", fg=self.GREEN, bg=self.CARD)
        self.lbl_ext.pack(side="left", fill="x", expand=True)

        r2b = tk.Frame(prof_frame, bg=self.CARD)
        r2b.pack(fill="x")
        tk.Label(r2b, text="Pose guardada:", width=20, anchor="w", fg=self.MUTED, bg=self.CARD).pack(side="left")
        self.cmb_ext = ttk.Combobox(r2b, textvariable=self.var_ext_choice, width=32, state="readonly")
        self.cmb_ext.pack(side="left", padx=(0, 6))
        tk.Button(r2b, text="Reutilizar / Activar", command=self._activate_extrinsics,
                  bg=self.ACCENT, fg="white", relief="flat", padx=8).pack(side="left", padx=3)
        tk.Button(r2b, text="Guardar actual como...", command=self._save_extrinsics_as,
                  bg="#2e3644", fg=self.FG, relief="flat", padx=8).pack(side="left", padx=3)
        tk.Button(r2b, text="Rebuild Firmware", command=self._manual_rebuild,
                  bg="#2e3644", fg=self.FG, relief="flat", padx=8).pack(side="left", padx=3)
        tk.Button(r2b, text="Borrar perfil", command=lambda: self._delete_profile("extrinsics"),
                  bg="#3b2528", fg=self.RED, relief="flat", padx=8).pack(side="left", padx=3)

        # Card 2: Execution Modules (4 Pipeline Tools)
        mod_frame = tk.LabelFrame(
            self.root, text=" 2. Modulos de Calibracion, Evaluacion Fisica y Radar Interactivo ",
            bg=self.CARD, fg=self.ACCENT, padx=12, pady=10, font=("TkDefaultFont", 10, "bold"),
        )
        mod_frame.pack(fill="x", padx=12, pady=6)

        # Row A: Intrinsics + Extrinsics Launchers
        row_cal = tk.Frame(mod_frame, bg=self.CARD)
        row_cal.pack(fill="x", pady=4)

        b1 = tk.Frame(row_cal, bg="#232933", padx=10, pady=8)
        b1.pack(side="left", fill="both", expand=True, padx=(0, 6))
        tk.Label(b1, text="Paso A: Calibracion Intrinseca (OPCIONAL)", fg=self.FG, bg="#232933",
                 font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        tk.Label(b1, text="Tablero en pantalla (345x195mm). Saltar si reutilizas perfil de lente.",
                 fg=self.MUTED, bg="#232933", font=("TkDefaultFont", 9)).pack(anchor="w", pady=(2, 6))
        tk.Button(b1, text="Ejecutar Intrinsics Calibrator", command=lambda: self._launch("intrinsics"),
                  bg="#34495e", fg="white", relief="flat", padx=10, pady=5).pack(anchor="w")

        b2 = tk.Frame(row_cal, bg="#232933", padx=10, pady=8)
        b2.pack(side="left", fill="both", expand=True, padx=(6, 0))
        tk.Label(b2, text="Paso B: Calibracion Extrinseca (Movil en Suelo)", fg=self.FG, bg="#232933",
                 font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        tk.Label(b2, text="AprilTag 36h11 ID 0 en movil (72mm/64mm). Usa intrinsecas activas si existen.",
                 fg=self.MUTED, bg="#232933", font=("TkDefaultFont", 9)).pack(anchor="w", pady=(2, 6))
        b2_opts = tk.Frame(b2, bg="#232933")
        b2_opts.pack(fill="x")
        tk.Button(b2_opts, text="Ejecutar Extrinsics Calibrator", command=lambda: self._launch("extrinsics"),
                  bg=self.ACCENT, fg="white", relief="flat", padx=10, pady=5).pack(side="left")
        tk.Label(b2_opts, text="  Puntos:", fg=self.MUTED, bg="#232933").pack(side="left")
        tk.Spinbox(b2_opts, from_=3, to=9, textvariable=self.var_ext_points, width=3).pack(side="left", padx=4)

        # Row B: Physical Guided GUI + SAR Floor Radar
        row_run = tk.Frame(mod_frame, bg=self.CARD)
        row_run.pack(fill="x", pady=(8, 2))

        b3 = tk.Frame(row_run, bg="#232933", padx=10, pady=8)
        b3.pack(side="left", fill="both", expand=True, padx=(0, 6))
        tk.Label(b3, text="Paso C: Evaluacion Fisica Guiada (physical_guided_gui.py)", fg=self.FG, bg="#232933",
                 font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        tk.Label(b3, text="Guia visual + 100 frames + ajuste Agentic AI opcional si falla Recall/FPR.",
                 fg=self.MUTED, bg="#232933", font=("TkDefaultFont", 9)).pack(anchor="w", pady=(2, 6))
        b3_opts = tk.Frame(b3, bg="#232933")
        b3_opts.pack(fill="x", pady=(0, 6))
        tk.Label(b3_opts, text="Distr:", fg=self.MUTED, bg="#232933").pack(side="left")
        tk.Spinbox(b3_opts, from_=0, to=6, textvariable=self.var_hil_dist, width=2).pack(side="left", padx=3)
        tk.Label(b3_opts, text="Frames:", fg=self.MUTED, bg="#232933").pack(side="left")
        tk.Spinbox(b3_opts, from_=30, to=200, increment=10, textvariable=self.var_hil_frames, width=4).pack(side="left", padx=3)
        tk.Label(b3_opts, text="Filtro:", fg=self.MUTED, bg="#232933").pack(side="left")
        ttk.Combobox(b3_opts, textvariable=self.var_hil_filter,
                     values=["none", "clahe", "mean", "gaussian", "temporal"], width=8, state="readonly").pack(side="left", padx=3)
        b3_ai = tk.Frame(b3, bg="#232933")
        b3_ai.pack(fill="x")
        tk.Checkbutton(b3_ai, text="Agentic AI (--agentic)", variable=self.var_hil_agentic,
                       bg="#232933", fg=self.AMBER, selectcolor="#14171c",
                       activebackground="#232933").pack(side="left")
        ttk.Combobox(b3_ai, textvariable=self.var_hil_backend, values=["auto", "heuristic", "llm"],
                     width=9, state="readonly").pack(side="left", padx=6)
        tk.Button(b3_ai, text="Lanzar Physical Guided GUI", command=lambda: self._launch("physical_hil"),
                  bg="#8e44ad", fg="white", relief="flat", padx=10, pady=5).pack(side="right")

        b4 = tk.Frame(row_run, bg="#232933", padx=10, pady=8)
        b4.pack(side="left", fill="both", expand=True, padx=(6, 0))
        tk.Label(b4, text="Paso D: Interactive SAR Floor Radar", fg=self.FG, bg="#232933",
                 font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        tk.Label(b4, text="Camara en vivo + radar metrico 2D en cm con posicion SAR, obstaculos y ruta.",
                 fg=self.MUTED, bg="#232933", font=("TkDefaultFont", 9)).pack(anchor="w", pady=(2, 18))
        tk.Button(b4, text="Lanzar Interactive SAR Floor Radar", command=lambda: self._launch("radar"),
                  bg=self.GREEN, fg="white", relief="flat", padx=12, pady=8,
                  font=("TkDefaultFont", 10, "bold")).pack(anchor="w")

        # Bottom Process Status & Console Log
        log_frame = tk.LabelFrame(
            self.root, text=" 3. Consola de Actividad ", bg=self.CARD, fg=self.ACCENT,
            padx=10, pady=8, font=("TkDefaultFont", 10, "bold"),
        )
        log_frame.pack(fill="both", expand=True, padx=12, pady=(6, 12))

        bar = tk.Frame(log_frame, bg=self.CARD)
        bar.pack(fill="x", pady=(0, 4))
        tk.Label(bar, textvariable=self.var_running, fg=self.AMBER, bg=self.CARD).pack(side="left")
        tk.Button(bar, text="Detener subproceso", command=self._stop_proc,
                  bg="#3b2528", fg=self.RED, relief="flat", padx=8).pack(side="right")

        self.txt_log = tk.Text(log_frame, height=10, bg="#0d1014", fg="#d7e0ea",
                               font=("Monospace", 9), relief="flat", state="disabled")
        self.txt_log.pack(fill="both", expand=True)

    # ------------------------------------------------------------------ Helpers
    def _log(self, msg: str) -> None:
        self._log_q.put(msg.rstrip())

    def _poll_logs(self) -> None:
        tk = self.tk
        lines: List[str] = []
        while True:
            try:
                lines.append(self._log_q.get_nowait())
            except queue.Empty:
                break
        if lines:
            self.txt_log.configure(state="normal")
            for ln in lines:
                self.txt_log.insert("end", ln + "\n")
            self.txt_log.see("end")
            self.txt_log.configure(state="disabled")
        self.root.after(100, self._poll_logs)

    def refresh_usb(self) -> None:
        p = self.ctrl.detect_usb_port()
        self.var_port.set(p if p else "No detectada (usa Mock)")

    def refresh_all(self) -> None:
        self.refresh_usb()
        self.ctrl.mgr.seed_defaults_if_missing()
        self.var_intr_status.set(self.ctrl.mgr.active_intrinsics_status())
        self.var_ext_status.set(self.ctrl.mgr.active_extrinsics_status())

        intr_list = [p.name for p in self.ctrl.mgr.list_intrinsics()]
        ext_list = [p.name for p in self.ctrl.mgr.list_extrinsics()]
        self.cmb_intr["values"] = intr_list
        self.cmb_ext["values"] = ext_list

        active = self.ctrl.mgr.active_names()
        if active.get("active_intrinsics") in intr_list:
            self.var_intr_choice.set(active["active_intrinsics"] or "")
        elif intr_list and not self.var_intr_choice.get():
            self.var_intr_choice.set(intr_list[0])
        if active.get("active_extrinsics") in ext_list:
            self.var_ext_choice.set(active["active_extrinsics"] or "")
        elif ext_list and not self.var_ext_choice.get():
            self.var_ext_choice.set(ext_list[0])

    # ------------------------------------------------------------------ Profile Actions
    def _activate_intrinsics(self) -> None:
        name = self.var_intr_choice.get().strip()
        if not name:
            return
        try:
            self.ctrl.mgr.activate_intrinsics_profile(name, rebuild_firmware=True)
            self._log(f"[profiles] Activado perfil de intrinsecas '{name}' y firmware reconstruido.")
            self.refresh_all()
        except Exception as e:
            self.messagebox.showerror("Error", str(e))

    def _save_intrinsics_as(self) -> None:
        if not DEFAULT_INTRINSICS_PATH.exists():
            self.messagebox.showwarning("Sin archivo activo", "No hay config/camera_intrinsics.json activo para guardar.")
            return
        name = self.simpledialog.askstring("Guardar Intrinsecas", "Nombre del perfil de lente/camara:", parent=self.root)
        if name:
            try:
                dst = self.ctrl.mgr.save_intrinsics_profile(name)
                self._log(f"[profiles] Guardadas intrinsecas en {dst}")
                self.refresh_all()
            except Exception as e:
                self.messagebox.showerror("Error", str(e))

    def _clear_intrinsics(self) -> None:
        self.ctrl.mgr.clear_active_intrinsics(rebuild_firmware=True)
        self._log("[profiles] Intrinsecas activas omitidas (usando focal OV5640 nominal hasta que actives/calibres otra).")
        self.refresh_all()

    def _activate_extrinsics(self) -> None:
        name = self.var_ext_choice.get().strip()
        if not name:
            return
        try:
            self.ctrl.mgr.activate_extrinsics_profile(name, rebuild_firmware=True)
            self._log(f"[profiles] Activada pose extrinseca '{name}' y firmware reconstruido.")
            self.refresh_all()
        except Exception as e:
            self.messagebox.showerror("Error", str(e))

    def _save_extrinsics_as(self) -> None:
        if not DEFAULT_EXTRINSICS_PATH.exists():
            self.messagebox.showwarning("Sin archivo activo", "No hay config/floor_extrinsics.json activo para guardar.")
            return
        name = self.simpledialog.askstring("Guardar Extrinsecas", "Nombre del perfil de suelo/tripode:", parent=self.root)
        if name:
            try:
                dst = self.ctrl.mgr.save_extrinsics_profile(name)
                self._log(f"[profiles] Guardadas extrinsecas en {dst}")
                self.refresh_all()
            except Exception as e:
                self.messagebox.showerror("Error", str(e))

    def _delete_profile(self, kind: str) -> None:
        name = (self.var_intr_choice if kind == "intrinsics" else self.var_ext_choice).get().strip()
        if not name:
            return
        if self.messagebox.askyesno("Confirmar", f"Eliminar el perfil '{name}' ({kind})?"):
            self.ctrl.mgr.delete_profile(kind, name)
            self._log(f"[profiles] Eliminado perfil {kind}: {name}")
            self.refresh_all()

    def _manual_rebuild(self) -> None:
        try:
            out = build_deployed_firmware(
                intrinsics_path=DEFAULT_INTRINSICS_PATH,
                extrinsics_path=DEFAULT_EXTRINSICS_PATH,
                fov_path=DEFAULT_FOV_PATH,
                core_path=DEFAULT_CORE,
                output_path=DEFAULT_DEPLOYED,
            )
            self._log(f"[builder] Reconstruido firmware 3 secciones -> {out}")
        except Exception as e:
            self.messagebox.showerror("Error", str(e))

    # ------------------------------------------------------------------ Subprocess Launcher
    def _launch(self, tool: str) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self.messagebox.showwarning("Subproceso activo", f"Ya hay una ventana ejecutandose ({self._proc_tool}). Cierrala primero.")
            return

        mock = bool(self.var_mock.get())
        port = None if mock else self.ctrl.detect_usb_port()
        if not mock and not port:
            self.messagebox.showerror("OpenMV no detectada", "No se detecta la camara en USB. Conectala o activa Modo Mock.")
            return

        cmd = self.ctrl.build_command(
            tool,
            mock=mock,
            rotate=self.var_rotate.get(),
            port=port,
            ext_points=int(self.var_ext_points.get()),
            hil_distractors=int(self.var_hil_dist.get()),
            hil_frames=int(self.var_hil_frames.get()),
            hil_filter=self.var_hil_filter.get(),
            hil_agentic=bool(self.var_hil_agentic.get()),
            hil_backend=self.var_hil_backend.get(),
        )
        self._log(f"[studio] Lanzando {tool}: {' '.join(cmd)}")
        self._proc_tool = tool
        self.var_running.set(f"Ejecutando: {tool} ...")

        self._proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        def _reader(proc: subprocess.Popen, tool_name: str) -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                self._log(f"[{tool_name}] {line.rstrip()}")
            rc = proc.wait()
            self._log(f"[{tool_name}] Finalizado (codigo {rc}).")
            self.root.after(0, lambda: self._on_proc_exit(tool_name, rc))

        threading.Thread(target=_reader, args=(self._proc, tool), daemon=True).start()

    def _on_proc_exit(self, tool_name: str, rc: int) -> None:
        self.var_running.set("Listo (sin subproceso activo)")
        self._proc = None
        self._proc_tool = None
        if rc == 0 and tool_name in ("intrinsics", "extrinsics"):
            self._prompt_save_calibrated_profile(tool_name)
        self.refresh_all()

    def _prompt_save_calibrated_profile(self, kind: str) -> None:
        label = "Intrinsecas" if kind == "intrinsics" else "Extrinsecas"
        if self.messagebox.askyesno("Guardar perfil calibrado", f"Calibracion de {label} completada. Quieres guardarla como un perfil reutilizable con nombre?"):
            name = self.simpledialog.askstring(
                f"Guardar {label}", f"Nombre del nuevo perfil de {label.lower()}:", parent=self.root
            )
            if name:
                if kind == "intrinsics":
                    dst = self.ctrl.mgr.save_intrinsics_profile(name)
                else:
                    dst = self.ctrl.mgr.save_extrinsics_profile(name)
                self._log(f"[profiles] Guardado nuevo perfil {kind} -> {dst}")

    def _stop_proc(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            self._log(f"[studio] Senal SIGTERM enviada a {self._proc_tool}.")

    def _on_close(self) -> None:
        self._stop_proc()
        self.root.destroy()

    def run(self) -> int:
        self.root.mainloop()
        return 0


def run_smoke_test() -> int:
    ctrl = StudioController()
    print("Intrinsics status:", ctrl.mgr.active_intrinsics_status())
    print("Extrinsics status:", ctrl.mgr.active_extrinsics_status())
    print("Saved intrinsics profiles:", [p.name for p in ctrl.mgr.list_intrinsics()])
    print("Saved extrinsics profiles:", [p.name for p in ctrl.mgr.list_extrinsics()])
    for tool in ("intrinsics", "extrinsics", "physical_hil", "radar"):
        cmd = ctrl.build_command(tool, mock=True, hil_agentic=True)
        print(f"Command[{tool}]:", " ".join(cmd))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="SAR-EDGE-FORGE Standalone Studio")
    ap.add_argument("--mock", action="store_true", help="Default GUI toggle to Offline Mock mode")
    ap.add_argument("--smoke-test", action="store_true", help="Verify controller & profile manager without launching GUI")
    args = ap.parse_args()
    if args.smoke_test:
        return run_smoke_test()
    return SarEdgeStudioApp(mock_default=args.mock).run()


if __name__ == "__main__":
    raise SystemExit(main())
