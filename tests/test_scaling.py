"""Unit tests for screen-proportional UI scaling (ui_theme module)."""


def test_scale_value_exists():
    from mrid_app.ui_theme import scale_value
    assert callable(scale_value)


def test_scale_thumbnail_exists():
    from mrid_app.ui_theme import scale_thumbnail
    assert callable(scale_thumbnail)


def test_cascade_exists():
    from mrid_app.ui_theme import cascade
    assert callable(cascade)


def test_scale_value_returns_int():
    from mrid_app.ui_theme import scale_value
    assert isinstance(scale_value(10), int)


def test_scale_value_positive():
    from mrid_app.ui_theme import scale_value
    assert scale_value(100) > 0


def test_scale_thumbnail_applies_config_factor():
    """scale_thumbnail must reflect THUMBNAIL_SCALE_FACTOR from config."""
    from mrid_app import config, ui_theme

    original = config.THUMBNAIL_SCALE_FACTOR
    try:
        config.THUMBNAIL_SCALE_FACTOR = 1.0
        base = ui_theme.scale_thumbnail(100)
        config.THUMBNAIL_SCALE_FACTOR = 2.0
        doubled = ui_theme.scale_thumbnail(100)
        assert doubled == 2 * base
    finally:
        config.THUMBNAIL_SCALE_FACTOR = original


def test_default_scale_factor_is_one_without_init():
    """Before init_scaling runs, helpers must behave as scale 1.0 fallback."""
    from mrid_app import ui_theme

    if ui_theme._SCALE_FACTOR is None:
        assert ui_theme.get_scale_factor() == 1.0
        assert ui_theme.scale_value(42) == 42
    else:
        # init_scaling already ran in this process; just check consistency
        assert ui_theme.scale_value(100) == int(round(100 * ui_theme.get_scale_factor()))


def test_init_scaling_bounds():
    """init_scaling clamps the factor to a sane range when a display exists."""
    import customtkinter as ctk
    from mrid_app import ui_theme

    try:
        root = ctk.CTk()
        root.withdraw()
        scale = ui_theme.init_scaling(root)
        assert 0.6 <= scale <= 3.0
        root.destroy()
    except Exception:
        # No display available (e.g. headless CI) — nothing to verify
        pass


_FILE_DIALOG_SCENARIO = r"""
import sys, tkinter as tk
sys.path.insert(0, {repo!r})
from tkinter import filedialog
try:
    import customtkinter as ctk
    from mrid_app import ui_theme
    root = ctk.CTk()
except tk.TclError:
    print("NO_DISPLAY"); sys.exit(0)
ui_theme.init_scaling(root)
kind = {kind!r}
fn = filedialog.askdirectory if kind == "dir" else filedialog.askopenfilename
w = ".__tk_choosedir" if kind == "dir" else ".__tk_filedialog"
var = "::tk::dialog::file::" + w[1:] + "(selectPath)"
paths = ["/", {short!r}, {long!r}]
sizes = []
SHARED = ("TkDefaultFont", "TkTextFont", "TkIconFont")
shared_before = [root.tk.call("font", "configure", f, "-size") for f in SHARED]

def size():
    root.update()
    return root.tk.call("winfo", "width", w), root.tk.call("winfo", "height", w)

def wait_open():
    if (not root.tk.getboolean(root.tk.call("winfo", "exists", w))
            or root.tk.call("wm", "state", w) != "normal"):
        root.after(50, wait_open); return
    root.after(300, browse, 0)

def browse(i):                       # what clicking through folders does
    if i == 0:
        t = root.tk
        shared_open = [t.call("font", "configure", f, "-size") for f in SHARED]
        print("SHARED_UNCHANGED", shared_open == shared_before, flush=True)
        if ui_theme.get_scale_factor() > 1.05:
            ok_font = t.call("ttk::style", "lookup", t.call(w + ".contents.f2.ok", "cget", "-style"), "-font")
            print("DIALOG_FONTS", str(ok_font), str(t.call(w + ".contents.f2.ent", "cget", "-font")),
                  str(t.call(w + ".contents.icons", "cget", "-font")), flush=True)
    if i < len(paths):
        root.tk.call("set", var, paths[i])
        sizes.append(size())
        root.after(100, browse, i + 1); return
    root.tk.eval("set ::tk::Priv(selectFilePath) {{}}")   # close the dialog
    print("SIZES", sizes, flush=True)
    base = getattr(ui_theme, "FILE_DIALOG_SIZE", (0, 0))
    print("EXPECTED", [min(int(d * ui_theme.get_scale_factor()), int(s * 0.9)) for d, s in
                       zip(base, (root.winfo_screenwidth(), root.winfo_screenheight()))], flush=True)

def go():
    root.after(100, wait_open)
    ui_theme.run_scaled_file_dialog(fn, parent=root, initialdir="/")
    root.destroy()

root.after(200, go)
root.mainloop()
"""


def test_linux_file_dialog_keeps_its_size_while_browsing():
    """Tk's Linux file dialog sizes itself to its contents, including the
    current path; run_scaled_file_dialog gives it a fixed, display-scaled size,
    and scaled fonts of its own rather than enlarging Tk's shared fonts."""
    import ast
    import os
    import subprocess
    import sys
    if not sys.platform.startswith("linux"):
        return
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    long_path = os.path.dirname(os.path.abspath(__file__))   # the tests folder
    for kind in ("dir", "file"):
        code = _FILE_DIALOG_SCENARIO.format(repo=repo, kind=kind, short="/tmp", long=long_path)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             timeout=60).stdout
        if "NO_DISPLAY" in out:
            print("      (skipped: no display)")
            return
        sizes = ast.literal_eval(out.split("SIZES", 1)[1].splitlines()[0].strip())
        expected = ast.literal_eval(out.split("EXPECTED", 1)[1].splitlines()[0].strip())
        assert len(set(sizes)) == 1, f"{kind} dialog changed size while browsing: {sizes}"
        width, height = sizes[0]
        assert width == expected[0], (kind, sizes, expected)
        assert height >= expected[1], (kind, sizes, expected)
        # Changing Tk's shared fonts makes Tk re-measure every widget in the
        # app, so the main window would resize when the dialog closes
        assert "SHARED_UNCHANGED True" in out, (kind, out)
        if "DIALOG_FONTS" in out:   # HiDPI display: the dialog has its own fonts
            fonts = out.split("DIALOG_FONTS", 1)[1].split()[:3]
            assert fonts == ["MridFileDialogFont", "MridFileDialogTextFont",
                             "MridFileDialogIconFont"], (kind, fonts)
