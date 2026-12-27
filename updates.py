"""Installing the app for this Windows user, and keeping it up to date.

There is only one file, C1Viewer.exe. Run with --install, it copies itself into place,
adds shortcuts and an entry in Windows Settings, and starts the copy. An update is the
same thing done by a newer C1Viewer.exe, downloaded from the project's GitHub releases.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

NAME = "C1 Viewer"
REPO = "willhrom/LiDar-Viewer"
LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
FILES = f"https://github.com/{REPO}/releases/download/"
ENTRY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\C1Viewer"
BIGGEST = 200_000_000

LINKS = """$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
foreach ($place in $env:C1_PLACES.Split(',')) {
  $file = Join-Path ([Environment]::GetFolderPath($place)) 'C1 Viewer.lnk'
  if ($env:C1_TARGET) {
    $link = $shell.CreateShortcut($file)
    $link.TargetPath = $env:C1_TARGET
    $link.WorkingDirectory = Split-Path $env:C1_TARGET
    $link.IconLocation = $env:C1_TARGET + ',0'
    $link.Description = 'Ranging and room mapping for the RPLIDAR C1'
    $link.Save()
  } elseif (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file }
}"""


MAPS = r"Software\Classes\.c1map"            # so that a map opens with a double click
OPENS = r"Software\Classes\C1Viewer.Map"


def packaged():
    """True when this is the built Windows app, not the Python source."""
    return sys.platform == "win32" and getattr(sys, "frozen", False)


def home():
    return os.path.join(os.environ["LOCALAPPDATA"], "Programs", NAME)


def target():
    return os.path.join(home(), "C1Viewer.exe")


def installed():
    return packaged() and os.path.normcase(os.path.abspath(sys.executable)) \
        == os.path.normcase(os.path.abspath(target()))


def newer(tag, than):
    """Whether a release tag such as v5.1 is a later version."""
    def numbers(v):
        return [int(n) for n in v.lstrip("v").split(".")]
    return bool(re.fullmatch(r"v?\d+(\.\d+){1,3}", tag)) and numbers(tag) > numbers(than)


def launch(*command):
    """Start another copy of a packaged app, unpacked afresh and on its own."""
    subprocess.Popen(command, env={**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"},
                     close_fds=True, creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))


def _links(places, exe=""):
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", LINKS],
                   env={**os.environ, "C1_PLACES": ",".join(places), "C1_TARGET": exe},
                   check=True, timeout=60, creationflags=subprocess.CREATE_NO_WINDOW)


def _tell(text, question=False):
    import ctypes
    return ctypes.windll.user32.MessageBoxW(None, text, NAME, 0x24 if question else 0x30) == 6


def _files_changed():
    """Tell Explorer that file types have changed."""
    import ctypes
    ctypes.windll.shell32.SHChangeNotify(0x08000000, 0, None, None)


def install(version, quiet=False):
    """Copy this program into place and start the copy. Returns an exit code."""
    import winreg
    exe, fresh = target(), target() + ".new"
    try:
        os.makedirs(home(), exist_ok=True)
        shutil.copyfile(sys.executable, fresh)
        end = time.monotonic() + 105
        while True:                      # an older copy may still be closing
            try:
                os.replace(fresh, exe)
                break
            except PermissionError:
                if time.monotonic() > end:
                    raise
                time.sleep(0.5)
        try:
            winreg.CloseKey(winreg.OpenKey(winreg.HKEY_CURRENT_USER, ENTRY))
            places = ["Programs"]        # an update leaves the desktop as it is
        except FileNotFoundError:
            places = ["Programs", "Desktop"]
        _links(places, exe)
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, ENTRY) as key:
            for name, value in (("DisplayName", NAME), ("DisplayVersion", version),
                                ("Publisher", REPO.split("/")[0]), ("DisplayIcon", exe),
                                ("InstallLocation", home()),
                                ("UninstallString", f'"{exe}" --uninstall')):
                winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)
            for name, value in (("NoModify", 1), ("NoRepair", 1),
                                ("EstimatedSize", os.path.getsize(exe) // 1024)):
                winreg.SetValueEx(key, name, 0, winreg.REG_DWORD, value)
        for path, value in ((MAPS, "C1Viewer.Map"), (OPENS, "C1 Viewer map"),
                            (OPENS + r"\DefaultIcon", f'"{exe}",0'),
                            (OPENS + r"\shell\open\command", f'"{exe}" "%1"')):
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, path) as key:
                winreg.SetValueEx(key, "", 0, winreg.REG_SZ, value)
        _files_changed()
    except (OSError, subprocess.SubprocessError) as e:
        if not quiet:
            _tell(f"{NAME} couldn't be installed. Close any open {NAME} window and try "
                  f"again.\n\n{e}")
        return 1
    if not quiet:
        launch(exe)
    return 0


def uninstall(quiet=False):
    """Remove the app, its shortcuts and its entry. Maps and settings stay."""
    import winreg
    if not quiet and not _tell(f"Remove {NAME}? Your maps and settings are kept.", True):
        return 0
    try:
        _links(["Programs", "Desktop"])
        for path in (OPENS + r"\shell\open\command", OPENS + r"\shell\open", OPENS + r"\shell",
                     OPENS + r"\DefaultIcon", OPENS, MAPS, ENTRY):
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, path)
            except FileNotFoundError:
                pass
        _files_changed()
    except FileNotFoundError:
        pass
    except (OSError, subprocess.SubprocessError):
        return 1
    # A running program can't delete itself, so this waits a few seconds and then does it.
    # rmdir only removes the folder if nothing else was put in it.
    subprocess.Popen(f'cmd /c ping -n 6 127.0.0.1 >nul & del "{target()}" & rmdir "{home()}"',
                     cwd=os.environ["LOCALAPPDATA"], creationflags=subprocess.CREATE_NO_WINDOW)
    return 0


class Updater:
    """Looks for a newer release in the background. The window polls state()."""

    def __init__(self, version, folder):
        self.version, self.folder = version, folder
        self.found = None            # (version, address, size, sha256)
        self.status, self.progress = "", 0.0
        self.leaving = False         # the app should close, so that the new one can start
        if packaged():
            shutil.rmtree(folder, ignore_errors=True)
            threading.Thread(target=self._watch, daemon=True).start()

    def state(self):
        return {"canInstall": packaged() and not installed(), "status": self.status,
                "progress": round(self.progress, 2), "leaving": self.leaving,
                "update": self.found[0] if self.found and installed() else None}

    def _watch(self):
        while True:
            try:
                self.look()
            except (OSError, ValueError, KeyError, TypeError):
                pass                 # offline, or no release yet
            time.sleep(600)

    def look(self):
        request = urllib.request.Request(LATEST, headers={
            "Accept": "application/vnd.github+json", "User-Agent": "C1Viewer"})
        with urllib.request.urlopen(request, timeout=15) as reply:
            self.consider(json.loads(reply.read(2_000_000)))

    def consider(self, release):
        """Keep a release if it's newer and says exactly which file it offers."""
        tag = str(release["tag_name"])
        if not newer(tag, self.version):
            return
        for asset in release["assets"]:
            digest = str(asset.get("digest") or "")
            if asset["name"] == "C1Viewer.exe" and 0 < int(asset["size"]) < BIGGEST \
                    and asset["browser_download_url"].startswith(FILES) \
                    and re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
                self.found = (tag.lstrip("v"), asset["browser_download_url"],
                              int(asset["size"]), digest[7:])

    def install(self):
        """Put this very copy in place, and hand over to it."""
        if packaged() and not installed():
            launch(sys.executable, "--install")
            self.leaving = True

    def update(self):
        if self.found and installed() and self.status != "downloading":
            self.status, self.progress = "downloading", 0.0
            threading.Thread(target=self._update, daemon=True).start()

    def _update(self):
        try:
            launch(self.download(), "--install")
            self.status, self.leaving = "starting", True
        except (OSError, ValueError):
            self.status = "failed"

    def download(self):
        """Fetch the found release and check it, byte for byte. Returns its path."""
        version, address, size, sha256 = self.found
        os.makedirs(self.folder, exist_ok=True)
        path, seen, done = os.path.join(self.folder, "C1Viewer.exe"), hashlib.sha256(), 0
        request = urllib.request.Request(address, headers={"User-Agent": "C1Viewer"})
        with urllib.request.urlopen(request, timeout=30) as reply, open(path, "wb") as f:
            while chunk := reply.read(1 << 18):
                done += len(chunk)
                if done > size:
                    break
                seen.update(chunk)
                f.write(chunk)
                self.progress = done / size
        if done != size or seen.hexdigest() != sha256:
            os.remove(path)
            raise ValueError("the download doesn't match the release")
        return path
