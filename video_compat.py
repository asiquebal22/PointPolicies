"""Adapt equivalent FFmpeg frame-passthrough flags without editing frozen code."""
import re
import shutil
import subprocess


def passthrough_option(help_text):
    if re.search(r"(?m)^\s*-vsync(?:\s|\[)", help_text):
        return "-vsync"
    if re.search(r"(?m)^\s*-fps_mode(?:\s|\[)", help_text):
        return "-fps_mode"
    raise RuntimeError("FFmpeg has neither -vsync nor -fps_mode frame passthrough support")


class FFmpegSubprocess:
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)

    def Popen(self, args, *positional, **kwargs):
        if isinstance(args, (list, tuple)) and args and str(args[0]).endswith("ffmpeg"):
            args = list(args)
            for i in range(len(args) - 1):
                if args[i:i + 2] == ["-vsync", "0"]:
                    args[i:i + 2] = ["-fps_mode", "passthrough"]
        return self.original.Popen(args, *positional, **kwargs)


def prepare_overlay():
    """Only replace the removed option when the installed FFmpeg requires it."""
    import visualize
    executable = shutil.which("ffmpeg")
    if not executable or isinstance(visualize.subprocess, FFmpegSubprocess):
        return
    result = subprocess.run([executable, "-hide_banner", "-h", "full"],
                            capture_output=True, text=True, timeout=15, check=True)
    help_text = result.stdout + result.stderr
    if passthrough_option(help_text) == "-vsync":
        return
    # Scope adaptation to the visualization module, not Python's global subprocess.
    visualize.subprocess = FFmpegSubprocess(subprocess)
    print("Overlay: using FFmpeg -fps_mode passthrough (equivalent to legacy -vsync 0)", flush=True)
