from __future__ import annotations

import os
import queue
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from .camera import CameraWorker, FramePacket
from .config import (
    ACCENT,
    ACCENT_HOVER,
    APP_NAME,
    APP_VERSION,
    BG,
    BORDER,
    DANGER,
    FRAME_QUEUE_SIZE,
    MUTED,
    OUTPUT_DIR,
    PANEL,
    PANEL_ALT,
    STATUS_QUEUE_SIZE,
    TEXT,
    VIDEO_BG,
)


class PersonDetectionApp:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title(f"{APP_NAME} {APP_VERSION}")
        self.root.geometry("1240x790")
        self.root.minsize(1000, 680)
        self.root.configure(bg=BG)

        self.frame_queue: queue.Queue[FramePacket] = queue.Queue(
            maxsize=FRAME_QUEUE_SIZE
        )
        self.status_queue: queue.Queue[tuple[str, str]] = queue.Queue(
            maxsize=STATUS_QUEUE_SIZE
        )
        self.worker: CameraWorker | None = None
        self.current_photo: ImageTk.PhotoImage | None = None
        self.last_packet: FramePacket | None = None
        self.recording_requested = False

        self.camera_index = tk.IntVar(value=0)
        self.engine = tk.StringVar(value="YOLO (recommended)")
        self.confidence = tk.DoubleVar(value=0.45)
        self.confidence_text = tk.StringVar(value="45%")
        self.status_text = tk.StringVar(value="Ready")
        self.person_count_text = tk.StringVar(value="0")
        self.fps_text = tk.StringVar(value="0.0")
        self.model_text = tk.StringVar(value="—")

        self._configure_styles()
        self._build_ui()
        self._bind_shortcuts()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(30, self._poll_queues)

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "TCombobox",
            fieldbackground=PANEL_ALT,
            background=PANEL_ALT,
            foreground=TEXT,
            arrowcolor=TEXT,
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
            padding=6,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", PANEL_ALT)],
            foreground=[("readonly", TEXT)],
            selectbackground=[("readonly", PANEL_ALT)],
            selectforeground=[("readonly", TEXT)],
        )
        style.configure(
            "TSpinbox",
            fieldbackground=PANEL_ALT,
            foreground=TEXT,
            arrowcolor=TEXT,
            bordercolor=BORDER,
            padding=6,
        )
        style.configure(
            "Horizontal.TScale",
            background=PANEL,
            troughcolor=PANEL_ALT,
            bordercolor=PANEL,
            lightcolor=PANEL,
            darkcolor=PANEL,
        )

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg=BG, height=72)
        header.pack(fill="x", padx=24, pady=(18, 10))
        header.pack_propagate(False)

        title_wrap = tk.Frame(header, bg=BG)
        title_wrap.pack(side="left", fill="y")
        tk.Label(
            title_wrap,
            text=APP_NAME,
            bg=BG,
            fg=TEXT,
            font=("Segoe UI Semibold", 20),
        ).pack(anchor="w")
        tk.Label(
            title_wrap,
            text="Private, local, real-time laptop camera monitoring",
            bg=BG,
            fg=MUTED,
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(2, 0))

        self.live_badge = tk.Label(
            header,
            text="●  OFFLINE",
            bg=PANEL,
            fg=MUTED,
            font=("Segoe UI Semibold", 10),
            padx=14,
            pady=8,
        )
        self.live_badge.pack(side="right", pady=12)

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 16))
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(0, weight=1)

        video_card = tk.Frame(
            body,
            bg=PANEL,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        video_card.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        video_card.grid_rowconfigure(0, weight=1)
        video_card.grid_columnconfigure(0, weight=1)

        self.video_label = tk.Label(
            video_card,
            bg=VIDEO_BG,
            fg=MUTED,
            text="Camera preview will appear here\n\nPress Start Camera",
            font=("Segoe UI", 14),
            justify="center",
        )
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        self.video_label.bind("<Configure>", lambda _event: self._refresh_last_frame())

        metrics = tk.Frame(video_card, bg=PANEL)
        metrics.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 14))
        for column in range(3):
            metrics.grid_columnconfigure(column, weight=1)

        self._metric_card(metrics, 0, "PERSONS", self.person_count_text)
        self._metric_card(metrics, 1, "FPS", self.fps_text)
        self._metric_card(metrics, 2, "DETECTOR", self.model_text)

        sidebar = tk.Frame(
            body,
            bg=PANEL,
            width=310,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        sidebar.grid(row=0, column=1, sticky="ns")
        sidebar.grid_propagate(False)

        tk.Label(
            sidebar,
            text="Detection Controls",
            bg=PANEL,
            fg=TEXT,
            font=("Segoe UI Semibold", 14),
        ).pack(anchor="w", padx=20, pady=(22, 18))

        self._field_label(sidebar, "Camera index")
        camera_spin = ttk.Spinbox(
            sidebar,
            from_=0,
            to=9,
            textvariable=self.camera_index,
            width=8,
        )
        camera_spin.pack(fill="x", padx=20, pady=(0, 14))

        self._field_label(sidebar, "Detection engine")
        engine_box = ttk.Combobox(
            sidebar,
            textvariable=self.engine,
            values=("YOLO (recommended)", "HOG (offline)"),
            state="readonly",
        )
        engine_box.pack(fill="x", padx=20, pady=(0, 14))

        confidence_row = tk.Frame(sidebar, bg=PANEL)
        confidence_row.pack(fill="x", padx=20)
        tk.Label(
            confidence_row,
            text="Minimum confidence",
            bg=PANEL,
            fg=MUTED,
            font=("Segoe UI", 10),
        ).pack(side="left")
        tk.Label(
            confidence_row,
            textvariable=self.confidence_text,
            bg=PANEL,
            fg=ACCENT,
            font=("Segoe UI Semibold", 10),
        ).pack(side="right")

        confidence_scale = ttk.Scale(
            sidebar,
            from_=0.20,
            to=0.90,
            variable=self.confidence,
            command=self._on_confidence_change,
        )
        confidence_scale.pack(fill="x", padx=20, pady=(6, 20))

        self.start_button = self._button(
            sidebar,
            "Start Camera",
            self.start_camera,
            ACCENT,
            ACCENT_HOVER,
        )
        self.start_button.pack(fill="x", padx=20, pady=(0, 10))

        self.snapshot_button = self._button(
            sidebar,
            "Save Snapshot  [S]",
            self.save_snapshot,
            PANEL_ALT,
            BORDER,
            state="disabled",
        )
        self.snapshot_button.pack(fill="x", padx=20, pady=(0, 10))

        self.record_button = self._button(
            sidebar,
            "Start Recording  [R]",
            self.toggle_recording,
            PANEL_ALT,
            BORDER,
            state="disabled",
        )
        self.record_button.pack(fill="x", padx=20, pady=(0, 10))

        self.output_button = self._button(
            sidebar,
            "Open Output Folder",
            self.open_output_folder,
            PANEL_ALT,
            BORDER,
        )
        self.output_button.pack(fill="x", padx=20, pady=(0, 18))

        separator = tk.Frame(sidebar, bg=BORDER, height=1)
        separator.pack(fill="x", padx=20, pady=(2, 16))

        tk.Label(
            sidebar,
            text="Status",
            bg=PANEL,
            fg=MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w", padx=20)
        self.status_label = tk.Label(
            sidebar,
            textvariable=self.status_text,
            bg=PANEL,
            fg=TEXT,
            font=("Segoe UI", 10),
            wraplength=270,
            justify="left",
        )
        self.status_label.pack(anchor="w", fill="x", padx=20, pady=(5, 12))

        tk.Label(
            sidebar,
            text=(
                "Privacy: frames stay on your computer. YOLO downloads its "
                "small model only on the first run."
            ),
            bg=PANEL,
            fg=MUTED,
            font=("Segoe UI", 9),
            wraplength=270,
            justify="left",
        ).pack(side="bottom", anchor="w", padx=20, pady=20)

    def _metric_card(
        self, parent: tk.Widget, column: int, label: str, variable: tk.StringVar
    ) -> None:
        card = tk.Frame(
            parent,
            bg=PANEL_ALT,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        card.grid(
            row=0,
            column=column,
            sticky="ew",
            padx=(0 if column == 0 else 5, 0 if column == 2 else 5),
        )
        tk.Label(
            card,
            text=label,
            bg=PANEL_ALT,
            fg=MUTED,
            font=("Segoe UI Semibold", 8),
        ).pack(pady=(9, 1))
        tk.Label(
            card,
            textvariable=variable,
            bg=PANEL_ALT,
            fg=TEXT,
            font=("Segoe UI Semibold", 15),
        ).pack(pady=(0, 9))

    @staticmethod
    def _field_label(parent: tk.Widget, text: str) -> None:
        tk.Label(
            parent,
            text=text,
            bg=PANEL,
            fg=MUTED,
            font=("Segoe UI", 10),
        ).pack(anchor="w", padx=20, pady=(0, 6))

    def _button(
        self,
        parent: tk.Widget,
        text: str,
        command,
        background: str,
        activebackground: str,
        state: str = "normal",
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            state=state,
            bg=background,
            activebackground=activebackground,
            fg=TEXT,
            activeforeground=TEXT,
            disabledforeground="#657184",
            relief="flat",
            bd=0,
            cursor="hand2",
            font=("Segoe UI Semibold", 10),
            padx=12,
            pady=11,
        )

    def _bind_shortcuts(self) -> None:
        self.root.bind("<KeyPress-s>", lambda _event: self.save_snapshot())
        self.root.bind("<KeyPress-S>", lambda _event: self.save_snapshot())
        self.root.bind("<KeyPress-r>", lambda _event: self.toggle_recording())
        self.root.bind("<KeyPress-R>", lambda _event: self.toggle_recording())
        self.root.bind("<Escape>", lambda _event: self.stop_camera())

    def _on_confidence_change(self, _value: str) -> None:
        confidence = self.confidence.get()
        self.confidence_text.set(f"{confidence:.0%}")
        if self.worker is not None and self.worker.is_alive():
            self.worker.set_confidence(confidence)

    def start_camera(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.stop_camera()
            return

        try:
            index = int(self.camera_index.get())
        except (ValueError, tk.TclError):
            messagebox.showerror("Invalid camera", "Camera index must be a number.")
            return

        self._clear_queues()
        self.recording_requested = False
        self.worker = CameraWorker(
            camera_index=index,
            engine=self.engine.get(),
            confidence=self.confidence.get(),
            frame_queue=self.frame_queue,
            status_queue=self.status_queue,
        )
        self.worker.start()

        self.start_button.configure(text="Stop Camera", bg=DANGER)
        self.snapshot_button.configure(state="normal")
        self.record_button.configure(state="normal", text="Start Recording  [R]")
        self.live_badge.configure(text="●  STARTING", fg="#f4b860")
        self.status_text.set("Starting camera and loading detector...")

    def stop_camera(self) -> None:
        if self.worker is not None:
            self.worker.set_recording(False)
            self.worker.stop()
        self.worker = None
        self.recording_requested = False

        self.start_button.configure(text="Start Camera", bg=ACCENT)
        self.snapshot_button.configure(state="disabled")
        self.record_button.configure(state="disabled", text="Start Recording  [R]")
        self.live_badge.configure(text="●  OFFLINE", fg=MUTED)
        self.person_count_text.set("0")
        self.fps_text.set("0.0")
        self.model_text.set("—")
        self.status_text.set("Camera stopped.")

    def save_snapshot(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.worker.request_snapshot()

    def toggle_recording(self) -> None:
        if self.worker is None or not self.worker.is_alive():
            return

        self.recording_requested = not self.recording_requested
        self.worker.set_recording(self.recording_requested)

        if self.recording_requested:
            self.record_button.configure(text="Stop Recording  [R]", bg=DANGER)
            self.status_text.set("Starting recording...")
        else:
            self.record_button.configure(text="Start Recording  [R]", bg=PANEL_ALT)
            self.status_text.set("Stopping and saving recording...")

    def open_output_folder(self) -> None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = str(OUTPUT_DIR.resolve())
        try:
            if sys.platform.startswith("win"):
                os.startfile(path)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                os.system(f'open "{path}"')
            else:
                os.system(f'xdg-open "{path}" >/dev/null 2>&1 &')
        except Exception as exc:
            messagebox.showerror("Open folder", f"Could not open:\n{path}\n\n{exc}")

    def _clear_queues(self) -> None:
        for q in (self.frame_queue, self.status_queue):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

    def _poll_queues(self) -> None:
        latest_packet: FramePacket | None = None
        while True:
            try:
                latest_packet = self.frame_queue.get_nowait()
            except queue.Empty:
                break

        if latest_packet is not None:
            self.last_packet = latest_packet
            self._show_packet(latest_packet)

        while True:
            try:
                level, message = self.status_queue.get_nowait()
            except queue.Empty:
                break
            self._show_status(level, message)

        self.root.after(30, self._poll_queues)

    def _show_packet(self, packet: FramePacket) -> None:
        self.person_count_text.set(str(packet.person_count))
        self.fps_text.set(f"{packet.fps:.1f}")
        self.model_text.set(packet.detector_name)
        self.live_badge.configure(text="●  LIVE", fg=ACCENT)

        if packet.recording:
            self.record_button.configure(text="Stop Recording  [R]", bg=DANGER)
        elif not self.recording_requested:
            self.record_button.configure(text="Start Recording  [R]", bg=PANEL_ALT)

        self._render_frame(packet.frame_rgb)

    def _render_frame(self, frame_rgb) -> None:
        label_w = max(320, self.video_label.winfo_width())
        label_h = max(240, self.video_label.winfo_height())

        image = Image.fromarray(frame_rgb)
        image.thumbnail((label_w, label_h), Image.Resampling.LANCZOS)

        background = Image.new("RGB", (label_w, label_h), VIDEO_BG)
        x = (label_w - image.width) // 2
        y = (label_h - image.height) // 2
        background.paste(image, (x, y))

        self.current_photo = ImageTk.PhotoImage(background)
        self.video_label.configure(image=self.current_photo, text="")

    def _refresh_last_frame(self) -> None:
        if self.last_packet is not None:
            self._render_frame(self.last_packet.frame_rgb)

    def _show_status(self, level: str, message: str) -> None:
        self.status_text.set(message)
        colors = {
            "success": ACCENT,
            "error": DANGER,
            "info": TEXT,
        }
        self.status_label.configure(fg=colors.get(level, TEXT))

        if level == "error":
            self.live_badge.configure(text="●  ERROR", fg=DANGER)
            self.start_button.configure(text="Start Camera", bg=ACCENT)
            self.snapshot_button.configure(state="disabled")
            self.record_button.configure(state="disabled", text="Start Recording  [R]")
            self.recording_requested = False
            self.worker = None

    def _on_close(self) -> None:
        if self.worker is not None:
            self.worker.set_recording(False)
            self.worker.stop()
        self.root.after(100, self.root.destroy)

    def run(self) -> None:
        self.root.mainloop()
