# VisionGuard Person Detection

A polished Python desktop application that detects **people only** from your
laptop's built-in camera in real time.

## Main features

- Person-only YOLO detection
- Offline OpenCV HOG fallback
- Modern Tkinter desktop interface
- Live person count, confidence, and FPS
- Adjustable confidence threshold
- Annotated PNG snapshots
- Annotated MP4/AVI video recording
- Camera backend fallback for Windows
- Local processing: camera frames are not uploaded
- Clean shutdown and useful error messages

## Recommended system

- Windows 10 or Windows 11
- Python 3.10, 3.11, or 3.12 (64-bit)
- Laptop webcam
- 4 GB RAM minimum; 8 GB recommended
- Internet connection during initial setup and first YOLO launch

The program also includes Linux scripts. On Linux, Tkinter may need to be
installed separately with your system package manager.

## Windows installation

1. Extract this ZIP file.
2. Open the extracted `person_detection_app` folder.
3. Double-click `setup_windows.bat`.
4. Wait until it says setup completed.
5. Double-click `run_windows.bat`.

No administrator access is normally required. The setup creates a private
`.venv` environment inside the project folder.

## First YOLO launch

The recommended engine is **YOLO**. On its first start, Ultralytics downloads
the small official `yolo11n.pt` model. Later launches use the cached model.

For a fully offline start, select **HOG (offline)** before pressing Start
Camera. HOG requires no model download but is less accurate than YOLO.

## Using the app

- **Start Camera**: opens the selected laptop camera.
- **Camera index**: use `0` for the normal built-in camera. Try `1` if camera
  `0` is unavailable.
- **Detection engine**:
  - `YOLO (recommended)` gives better detection.
  - `HOG (offline)` works without downloading a model.
- **Minimum confidence**: higher values reduce weak detections.
- **Save Snapshot** or keyboard `S`: saves the annotated frame.
- **Start Recording** or keyboard `R`: records annotated video.
- **Esc**: stops the camera.
- **Open Output Folder**: opens saved snapshots and videos.

Files are saved under:

```text
output/
  snapshots/
  videos/
```

## Common camera problems

### Camera cannot open

1. Close Zoom, Teams, Discord, the Windows Camera app, and browser tabs using
   the camera.
2. Open Windows **Settings > Privacy & security > Camera**.
3. Enable camera access and desktop app camera access.
4. Restart the application.
5. Try camera index `1`.

### YOLO cannot download

Check the internet connection, or switch the engine to `HOG (offline)`.

### Low FPS

- Close other heavy applications.
- Reduce the camera resolution in `app/config.py`.
- Use HOG only for testing; YOLO nano is generally more accurate.
- A supported NVIDIA GPU may be used automatically by the underlying library.

## System check

Run this from the project folder after setup:

```bat
.venv\Scripts\python.exe check_system.py
```

## Project structure

```text
person_detection_app/
├── app/
│   ├── camera.py       Camera thread, drawing, recording, snapshots
│   ├── config.py       Application settings and colors
│   ├── detectors.py    YOLO and OpenCV HOG detector implementations
│   └── gui.py          Desktop user interface
├── models/             Optional local model files
├── output/             Generated snapshots and videos
├── check_system.py     Installation diagnostics
├── main.py             Application entry point
├── requirements.txt
├── setup_windows.bat
└── run_windows.bat
```

## Important note

This is a person-presence detector, not an identity or face-recognition
system. Detection is probabilistic and should not be used as the sole basis
for safety-critical decisions.
