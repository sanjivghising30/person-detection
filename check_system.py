from __future__ import annotations

import platform
import sys


def check_import(module_name: str, display_name: str) -> bool:
    try:
        module = __import__(module_name)
        version = getattr(module, "__version__", "installed")
        print(f"[OK] {display_name}: {version}")
        return True
    except Exception as exc:
        print(f"[FAIL] {display_name}: {exc}")
        return False


def main() -> int:
    print("VisionGuard System Check")
    print("=" * 40)
    print(f"Python: {sys.version.split()[0]}")
    print(f"Executable: {sys.executable}")
    print(f"Operating system: {platform.platform()}")
    print()

    checks = [
        check_import("cv2", "OpenCV"),
        check_import("PIL", "Pillow"),
        check_import("ultralytics", "Ultralytics"),
        check_import("tkinter", "Tkinter"),
    ]

    print()
    if all(checks):
        print("All required components are available.")
        return 0

    print("Some components are missing. Run setup_windows.bat.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
