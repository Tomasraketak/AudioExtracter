"""
Interactive setup & results viewer GUI for actid_video.

Primary UI: PyQt6 (matching Daidalos Ariadna V2 diagnostic console).
Automatic fallback: Tkinter + PIL interactive canvas picker (always available in
standard Python / AudioExtracter) when PyQt6 is not installed.
"""
from __future__ import annotations

from pathlib import Path
import webbrowser
from typing import Any, Callable

import cv2
import numpy as np

from .led_sync import LedRoi, auto_detect_led_roi, read_frame_at
from .target_tracker import SetupConfig, TargetSpec


def _bgr_to_rgb_bytes(frame_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def run_interactive_setup(
    video_path: str | Path,
    existing_setup: SetupConfig | None = None,
    axis: str = "X",
    frame_idx: int = 0,
) -> SetupConfig | None:
    """
    Open an interactive window showing frame `frame_idx` so the user can click:
      - Master RGB LED (or Auto-detect)
      - Moving target(s) (on nozzle, servo horn, or clamp)
      - Stationary reference target(s) on the rocket frame
    and set mount type & rolling-shutter readout time.

    Uses PyQt6 when available, otherwise falls back to Tkinter + PIL.
    Returns SetupConfig or None if cancelled.
    """
    frame_bgr = read_frame_at(video_path, frame_idx=frame_idx)
    try:
        import PyQt6  # noqa: F401
        return _run_setup_pyqt6(video_path, frame_bgr, existing_setup, axis)
    except ImportError:
        return _run_setup_tk(video_path, frame_bgr, existing_setup, axis)


def _run_setup_pyqt6(
    video_path: str | Path,
    frame_bgr: np.ndarray,
    existing_setup: SetupConfig | None,
    axis: str,
) -> SetupConfig | None:
    from PyQt6 import QtCore, QtGui, QtWidgets

    app = QtWidgets.QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QtWidgets.QApplication([])

    h, w = frame_bgr.shape[:2]
    rgb = _bgr_to_rgb_bytes(frame_bgr)
    qimg_base = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888).copy()

    state: dict[str, Any] = {
        "mode": "led",
        "led": existing_setup.led_roi if existing_setup else None,
        "moving": list(existing_setup.moving_targets) if existing_setup else [],
        "ref": list(existing_setup.ref_targets) if existing_setup else [],
        "result": None,
    }

    dlg = QtWidgets.QDialog()
    dlg.setWindowTitle(f"ACTID Video Setup — {Path(video_path).name} (Osa {axis})")
    dlg.resize(1120, 740)

    root = QtWidgets.QHBoxLayout(dlg)

    class ClickCanvas(QtWidgets.QLabel):
        clicked = QtCore.pyqtSignal(float, float)

        def __init__(self):
            super().__init__()
            self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.setMinimumSize(640, 400)
            self._scale = 1.0
            self._off_x = 0.0
            self._off_y = 0.0

        def redraw(self):
            pix = QtGui.QPixmap.fromImage(qimg_base)
            painter = QtGui.QPainter(pix)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)

            if state["led"] is not None:
                lr: LedRoi = state["led"]
                pen = QtGui.QPen(QtGui.QColor("#facc15"), max(2, int(w / 450)))
                painter.setPen(pen)
                r = lr.radius
                painter.drawRect(int(lr.x - r), int(lr.y - r), 2 * r, 2 * r)
                painter.drawText(int(lr.x + r + 4), int(lr.y), "LED")

            for i, t in enumerate(state["moving"]):
                pen = QtGui.QPen(QtGui.QColor("#22c55e"), max(2, int(w / 450)))
                painter.setPen(pen)
                painter.drawEllipse(QtCore.QPointF(t.x, t.y), float(t.radius), float(t.radius))
                painter.drawLine(int(t.x - 8), int(t.y), int(t.x + 8), int(t.y))
                painter.drawLine(int(t.x), int(t.y - 8), int(t.x), int(t.y + 8))
                painter.drawText(int(t.x + t.radius + 4), int(t.y), f"MOV {i + 1}")

            for i, t in enumerate(state["ref"]):
                pen = QtGui.QPen(QtGui.QColor("#38bdf8"), max(2, int(w / 450)))
                painter.setPen(pen)
                painter.drawEllipse(QtCore.QPointF(t.x, t.y), float(t.radius), float(t.radius))
                painter.drawText(int(t.x + t.radius + 4), int(t.y), f"REF {i + 1}")

            painter.end()
            scaled = pix.scaled(self.size(), QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                                QtCore.Qt.TransformationMode.SmoothTransformation)
            self._scale = scaled.width() / max(1, w)
            self._off_x = 0.5 * (self.width() - scaled.width())
            self._off_y = 0.5 * (self.height() - scaled.height())
            self.setPixmap(scaled)

        def resizeEvent(self, ev):
            super().resizeEvent(ev)
            self.redraw()

        def mousePressEvent(self, ev):
            if ev.button() == QtCore.Qt.MouseButton.LeftButton:
                px = (ev.position().x() - self._off_x) / max(1e-6, self._scale)
                py = (ev.position().y() - self._off_y) / max(1e-6, self._scale)
                if 0 <= px < w and 0 <= py < h:
                    self.clicked.emit(px, py)

    canvas = ClickCanvas()
    root.addWidget(canvas, 1)

    side = QtWidgets.QVBoxLayout()
    root.addLayout(side)

    info_lbl = QtWidgets.QLabel(
        "1. Klikněte na RGB LED Masteru (nebo použijte Auto-detekce LED).\n"
        "2. Klikněte na střed pohyblivého terče (X křížení kvadrantů).\n"
        "3. Klikněte na referenční terč na pevném rámu."
    )
    info_lbl.setWordWrap(True)
    side.addWidget(info_lbl)

    btn_led = QtWidgets.QRadioButton("Označit LED Masteru (žlutý čtverec)")
    btn_mov = QtWidgets.QRadioButton("Označit pohyblivý terč (zelený kruh)")
    btn_ref = QtWidgets.QRadioButton("Označit referenční terč (modrý kruh)")
    btn_led.setChecked(True)
    side.addWidget(btn_led)
    side.addWidget(btn_mov)
    side.addWidget(btn_ref)

    form = QtWidgets.QFormLayout()
    led_r_spin = QtWidgets.QSpinBox()
    led_r_spin.setRange(4, 80)
    led_r_spin.setValue(existing_setup.led_roi.radius if existing_setup else 12)
    form.addRow("Poloměr LED [px]", led_r_spin)

    tgt_r_spin = QtWidgets.QSpinBox()
    tgt_r_spin.setRange(8, 160)
    tgt_r_spin.setValue(existing_setup.moving_targets[0].radius if (existing_setup and existing_setup.moving_targets) else 22)
    form.addRow("Poloměr terče [px]", tgt_r_spin)

    mount_box = QtWidgets.QComboBox()
    mount_box.addItems(["nozzle", "servo", "clamp"])
    default_mount = existing_setup.mount if existing_setup else ("clamp" if axis == "C" else "nozzle")
    mount_box.setCurrentText(default_mount)
    form.addRow("Umístění terče", mount_box)

    ro_spin = QtWidgets.QDoubleSpinBox()
    ro_spin.setRange(0.0, 25.0)
    ro_spin.setDecimals(2)
    ro_spin.setSingleStep(0.5)
    ro_spin.setValue(existing_setup.t_readout_ms if existing_setup else 4.5)
    ro_spin.setSuffix(" ms")
    form.addRow("Rolling shutter readout", ro_spin)
    side.addLayout(form)

    status_lbl = QtWidgets.QLabel("")
    status_lbl.setWordWrap(True)
    side.addWidget(status_lbl)

    def _update_status():
        lt = f"({state['led'].x:.1f}, {state['led'].y:.1f})" if state["led"] else "není"
        status_lbl.setText(
            f"LED: {lt}\nPohyblivé terče: {len(state['moving'])}\nReferenční terče: {len(state['ref'])}"
        )

    def _on_click(px: float, py: float):
        if btn_led.isChecked():
            state["led"] = LedRoi(x=px, y=py, radius=led_r_spin.value())
            btn_mov.setChecked(True)
        elif btn_mov.isChecked():
            state["moving"].append(TargetSpec(name=f"mov_{len(state['moving']) + 1}", x=px, y=py,
                                              radius=tgt_r_spin.value(), role="moving"))
            if not state["ref"]:
                btn_ref.setChecked(True)
        else:
            state["ref"].append(TargetSpec(name=f"ref_{len(state['ref']) + 1}", x=px, y=py,
                                           radius=tgt_r_spin.value(), role="reference"))
        _update_status()
        canvas.redraw()

    canvas.clicked.connect(_on_click)

    btn_auto = QtWidgets.QPushButton("Auto-detekce LED")
    def _auto_led():
        state["led"] = auto_detect_led_roi(video_path, roi_radius=led_r_spin.value())
        _update_status()
        canvas.redraw()
    btn_auto.clicked.connect(_auto_led)
    side.addWidget(btn_auto)

    btn_clear = QtWidgets.QPushButton("Vymazat terče")
    def _clear():
        state["moving"].clear()
        state["ref"].clear()
        _update_status()
        canvas.redraw()
    btn_clear.clicked.connect(_clear)
    side.addWidget(btn_clear)

    side.addStretch(1)

    btns = QtWidgets.QHBoxLayout()
    ok_btn = QtWidgets.QPushButton("Uložit a pokračovat")
    cancel_btn = QtWidgets.QPushButton("Zrušit")
    btns.addWidget(ok_btn)
    btns.addWidget(cancel_btn)
    side.addLayout(btns)

    def _accept():
        if state["led"] is None:
            state["led"] = auto_detect_led_roi(video_path, roi_radius=led_r_spin.value())
        if not state["moving"]:
            QtWidgets.QMessageBox.warning(dlg, "Chybí terč", "Označte prosím alespoň jeden pohyblivý terč.")
            return
        state["result"] = SetupConfig(
            led_roi=state["led"],
            moving_targets=state["moving"],
            ref_targets=state["ref"],
            mount=mount_box.currentText(),
            t_readout_ms=float(ro_spin.value()),
        )
        dlg.accept()

    ok_btn.clicked.connect(_accept)
    cancel_btn.clicked.connect(dlg.reject)

    _update_status()
    QtCore.QTimer.singleShot(20, canvas.redraw)
    dlg.exec()
    if owns_app:
        app.quit()
    return state["result"]


def _run_setup_tk(
    video_path: str | Path,
    frame_bgr: np.ndarray,
    existing_setup: SetupConfig | None,
    axis: str,
) -> SetupConfig | None:
    """Tkinter + Pillow fallback setup picker (cross-platform without PyQt6)."""
    import tkinter as tk
    from tkinter import messagebox, ttk
    from PIL import Image, ImageTk

    h, w = frame_bgr.shape[:2]
    max_w, max_h = 900, 620
    scale = min(1.0, max_w / max(1, w), max_h / max(1, h))
    disp_w, disp_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))

    rgb = _bgr_to_rgb_bytes(frame_bgr)
    pil_img = Image.fromarray(rgb).resize((disp_w, disp_h), Image.Resampling.LANCZOS)

    own_root = tk._default_root is None
    win = tk.Tk() if own_root else tk.Toplevel()
    win.title(f"ACTID Video Setup — {Path(video_path).name} (Osa {axis})")

    state: dict[str, Any] = {
        "led": existing_setup.led_roi if existing_setup else None,
        "moving": list(existing_setup.moving_targets) if existing_setup else [],
        "ref": list(existing_setup.ref_targets) if existing_setup else [],
        "result": None,
    }

    main = ttk.Frame(win, padding=8)
    main.pack(fill="both", expand=True)

    canvas = tk.Canvas(main, width=disp_w, height=disp_h, bg="#111", highlightthickness=0)
    canvas.grid(row=0, column=0, rowspan=12, padx=(0, 10))
    tk_img = ImageTk.PhotoImage(pil_img, master=win)
    canvas.create_image(0, 0, anchor="nw", image=tk_img)

    mode_var = tk.StringVar(value="led")
    led_r_var = tk.IntVar(value=existing_setup.led_roi.radius if existing_setup else 12)
    tgt_r_var = tk.IntVar(value=existing_setup.moving_targets[0].radius if (existing_setup and existing_setup.moving_targets) else 22)
    mount_var = tk.StringVar(value=existing_setup.mount if existing_setup else ("clamp" if axis == "C" else "nozzle"))
    ro_var = tk.DoubleVar(value=existing_setup.t_readout_ms if existing_setup else 4.5)

    ttk.Label(main, text="Režim kliknutí:", font=("Segoe UI", 10, "bold")).grid(row=0, column=1, sticky="w")
    ttk.Radiobutton(main, text="1. LED Masteru (žlutá)", variable=mode_var, value="led").grid(row=1, column=1, sticky="w")
    ttk.Radiobutton(main, text="2. Pohyblivý terč (zelená)", variable=mode_var, value="moving").grid(row=2, column=1, sticky="w")
    ttk.Radiobutton(main, text="3. Referenční terč (modrá)", variable=mode_var, value="ref").grid(row=3, column=1, sticky="w")

    frm = ttk.Frame(main)
    frm.grid(row=4, column=1, sticky="ew", pady=8)
    ttk.Label(frm, text="Poloměr LED [px]:").grid(row=0, column=0, sticky="w")
    ttk.Spinbox(frm, from_=4, to=80, textvariable=led_r_var, width=8).grid(row=0, column=1, sticky="e")
    ttk.Label(frm, text="Poloměr terče [px]:").grid(row=1, column=0, sticky="w")
    ttk.Spinbox(frm, from_=8, to=160, textvariable=tgt_r_var, width=8).grid(row=1, column=1, sticky="e")
    ttk.Label(frm, text="Umístění terče:").grid(row=2, column=0, sticky="w")
    ttk.Combobox(frm, values=["nozzle", "servo", "clamp"], textvariable=mount_var, width=10, state="readonly").grid(row=2, column=1, sticky="e")
    ttk.Label(frm, text="Readout [ms]:").grid(row=3, column=0, sticky="w")
    ttk.Entry(frm, textvariable=ro_var, width=10).grid(row=3, column=1, sticky="e")

    status_var = tk.StringVar(value="")
    ttk.Label(main, textvariable=status_var, justify="left").grid(row=5, column=1, sticky="w", pady=6)

    def _redraw():
        canvas.delete("overlay")
        if state["led"] is not None:
            lr: LedRoi = state["led"]
            x, y, r = lr.x * scale, lr.y * scale, lr.radius * scale
            canvas.create_rectangle(x - r, y - r, x + r, y + r, outline="#facc15", width=2, tags="overlay")
            canvas.create_text(x + r + 16, y, text="LED", fill="#facc15", tags="overlay")
        for i, t in enumerate(state["moving"]):
            x, y, r = t.x * scale, t.y * scale, t.radius * scale
            canvas.create_oval(x - r, y - r, x + r, y + r, outline="#22c55e", width=2, tags="overlay")
            canvas.create_text(x + r + 22, y, text=f"MOV{i + 1}", fill="#22c55e", tags="overlay")
        for i, t in enumerate(state["ref"]):
            x, y, r = t.x * scale, t.y * scale, t.radius * scale
            canvas.create_oval(x - r, y - r, x + r, y + r, outline="#38bdf8", width=2, tags="overlay")
            canvas.create_text(x + r + 22, y, text=f"REF{i + 1}", fill="#38bdf8", tags="overlay")
        lt = f"({state['led'].x:.0f}, {state['led'].y:.0f})" if state["led"] else "není"
        status_var.set(f"LED: {lt}\nPohyblivé: {len(state['moving'])}\nReferenční: {len(state['ref'])}")

    def _on_click(ev):
        px = ev.x / scale
        py = ev.y / scale
        m = mode_var.get()
        if m == "led":
            state["led"] = LedRoi(x=px, y=py, radius=int(led_r_var.get()))
            mode_var.set("moving")
        elif m == "moving":
            state["moving"].append(TargetSpec(name=f"mov_{len(state['moving']) + 1}", x=px, y=py,
                                              radius=int(tgt_r_var.get()), role="moving"))
            if not state["ref"]:
                mode_var.set("ref")
        else:
            state["ref"].append(TargetSpec(name=f"ref_{len(state['ref']) + 1}", x=px, y=py,
                                           radius=int(tgt_r_var.get()), role="reference"))
        _redraw()

    canvas.bind("<Button-1>", _on_click)

    def _auto_led():
        state["led"] = auto_detect_led_roi(video_path, roi_radius=int(led_r_var.get()))
        _redraw()

    def _clear():
        state["moving"].clear()
        state["ref"].clear()
        _redraw()

    def _save():
        if state["led"] is None:
            state["led"] = auto_detect_led_roi(video_path, roi_radius=int(led_r_var.get()))
        if not state["moving"]:
            messagebox.showwarning("Chybí terč", "Klikněte prosím na alespoň jeden pohyblivý terč.", parent=win)
            return
        state["result"] = SetupConfig(
            led_roi=state["led"],
            moving_targets=state["moving"],
            ref_targets=state["ref"],
            mount=mount_var.get(),
            t_readout_ms=float(ro_var.get()),
        )
        win.destroy()

    ttk.Button(main, text="Auto-detekce LED", command=_auto_led).grid(row=6, column=1, sticky="ew", pady=2)
    ttk.Button(main, text="Vymazat terče", command=_clear).grid(row=7, column=1, sticky="ew", pady=2)
    ttk.Button(main, text="Uložit a pokračovat", command=_save).grid(row=9, column=1, sticky="ew", pady=(12, 2))
    ttk.Button(main, text="Zrušit", command=win.destroy).grid(row=10, column=1, sticky="ew", pady=2)

    _redraw()
    if own_root:
        win.mainloop()
    else:
        win.grab_set()
        win.wait_window()
    return state["result"]


def show_results_window(html_path: Path, result_dict: dict[str, Any]) -> None:
    """Open a lightweight PyQt6 summary dialog (or system browser for the HTML report)."""
    try:
        from PyQt6 import QtWidgets
    except ImportError:
        webbrowser.open(html_path.resolve().as_uri())
        return

    app = QtWidgets.QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QtWidgets.QApplication([])

    dlg = QtWidgets.QDialog()
    meta = result_dict["metadata"]
    cs = result_dict["clock_sync"]
    mp = result_dict["model"]["parameters"]
    dlg.setWindowTitle(f"ACTID Výsledky — Osa {meta['axis']}")
    dlg.resize(620, 440)
    lay = QtWidgets.QVBoxLayout(dlg)

    txt = QtWidgets.QPlainTextEdit()
    txt.setReadOnly(True)
    lines = [
        f"Osa: {meta['axis']} ({meta['unit']})",
        f"Skutečné FPS: {cs['fps_true']:.3f} fps (kontejner {cs['fps_container']:.2f} fps, drift {cs['clock_drift_ppm']:+.0f} ppm)",
        f"Synchronizace hodin: ±{cs['a_uncertainty_ms']:.2f} ms, P95 překročení {cs['p95_interval_violation_ms']:.2f} ms ({cs['n_inlier_edges']} hran)",
        f"Přesnost klasifikace LED: {cs['led_classification_accuracy'] * 100:.1f} %",
        f"Vybraný model: {result_dict['model']['selected_name']}",
        f"  tau = {mp['tau_ms']:.2f} ms, wn = {mp['wn_rads']:.1f} rad/s, zeta = {mp['zeta']:.2f}",
        f"  Vmax = {mp['vmax_primary']}, Amax = {mp['amax_primary']}, backlash = {mp['backlash_primary']}, gain = {mp['gain']:.4f}",
        "",
        f"HTML zpráva: {html_path}",
    ]
    txt.setPlainText("\n".join(lines))
    lay.addWidget(txt)

    row = QtWidgets.QHBoxLayout()
    open_btn = QtWidgets.QPushButton("Otevřít HTML zprávu v prohlížeči")
    open_btn.clicked.connect(lambda: webbrowser.open(html_path.resolve().as_uri()))
    close_btn = QtWidgets.QPushButton("Zavřít")
    close_btn.clicked.connect(dlg.accept)
    row.addWidget(open_btn)
    row.addWidget(close_btn)
    lay.addLayout(row)

    dlg.exec()
    if owns_app:
        app.quit()
