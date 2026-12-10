"""
Centralized CustomTkinter theming, scaling, and window placement for MRID.

All MRID windows share:
- A dark appearance that renders identically on Windows, macOS, and Linux.
- Screen-proportional scaling: the UI is designed against a 1920x1080
  reference and scaled so it occupies the same fraction of any screen.
- Deterministic cascaded placement of child windows relative to their parent.
"""

import collections
import os
import sys
import threading
import tkinter as tk
import tkinter.font

import customtkinter as ctk

from . import config
from .logging_config import get_logger

logger = get_logger()

class ToolTip:
    """Simple hover tooltip for a tkinter widget."""

    def __init__(self, widget, text=""):
        self.widget = widget
        self.text = text
        self._tip_win = None
        widget.bind("<Enter>", self._show, add="+")
        widget.bind("<Leave>", self._hide, add="+")

    def update_text(self, text):
        self.text = text

    def _show(self, _event=None):
        if not self.text:
            return
        try:
            x = self.widget.winfo_rootx() + 20
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
            self._tip_win = tw = tk.Toplevel(self.widget)
            tw.wm_overrideredirect(True)
            tw.wm_geometry(f"+{x}+{y}")
            tk.Label(tw, text=self.text, justify="left",
                     background=TOOLTIP_BG, foreground=TOOLTIP_FG,
                     relief="solid", borderwidth=1,
                     font=("TkDefaultFont", 9)).pack()
        except Exception:
            pass

    def _hide(self, _event=None):
        try:
            if self._tip_win:
                self._tip_win.destroy()
                self._tip_win = None
        except Exception:
            pass


# Reference screen size the UI was designed against
BASE_SCREEN_W = 1920
BASE_SCREEN_H = 1080

# Pixel offset between a child window and its parent in the cascade
CASCADE_STEP = 48

# Bounds for the user-adjustable UI scale multiplier (View > UI Scale)
USER_SCALE_MIN = 0.5
USER_SCALE_MAX = 2.5

# Base font sizes (points; scaled by the UI factor). BASE_FONT_SIZE applies to
# general CTk widgets (labels, entries, buttons, menubar); MENU_FONT_SIZE is the
# slightly smaller size used for the per-series label dropdowns (button + popup).
BASE_FONT_SIZE = 16
MENU_FONT_SIZE = 16

# ── Dark palette accents ──────────────────────────────────────────────────────
# (base, hover) pairs for state-colored buttons
GREEN = "#2e8b46"
GREEN_HOVER = "#27753b"
RED = "#b03a3a"
RED_HOVER = "#963131"
YELLOW = "#9c8a1c"
YELLOW_HOVER = "#857517"
ORANGE = "#c2691c"
ORANGE_HOVER = "#a85a17"
NEUTRAL = "#4a4a4a"
NEUTRAL_HOVER = "#5a5a5a"
DISABLED = "#333333"

# Background for image thumbnail panels (plain tk Labels)
PANEL_BG = "#1a1a1a"
# Tooltip colors
TOOLTIP_BG = "#2b2b2b"
TOOLTIP_FG = "#e0e0e0"

# Dark colors for classic tk.Menu widgets (the menubar and popup menus). On
# Linux these render via Tk and would otherwise be light; on macOS the native
# menubar ignores them.
MENU_BG = "#2b2b2b"
MENU_FG = "#dce4ee"
MENU_ACTIVE_BG = "#1f6aa5"
MENU_ACTIVE_FG = "#ffffff"
MENU_DISABLED_FG = "#777777"

# Set True when the Tk build can't load advanced fonts (no Xft) and falls back
# to the limited X core fonts, which are monospaced and lack non-Latin-1 glyphs.
_LIMITED_FONTS = False

# ASCII stand-ins for UI glyphs the limited core fonts can't render. Used only
# in limited-font mode so the normal glyphs still show on macOS/Windows/Xft Tk.
_GLYPH_FALLBACKS = {
    "▶ ": "", "▶": ">",   # play icon -> drop the icon+space (or '>')
    "←": "<-", "→": "->",  # nav arrows
    "✕": "X",              # close
    "—": "-", "–": "-", "−": "-",   # dashes / minus sign
    "✓": "OK", "✗": "X",   # check / cross
    "…": "...",            # ellipsis
}


def is_limited_fonts():
    return _LIMITED_FONTS


def t(text):
    """Downgrade non-ASCII UI glyphs to ASCII when the Tk build can't render
    them (limited-font fallback). Returns *text* unchanged otherwise, so the
    nice glyphs are kept on platforms whose Tk renders them."""
    if not _LIMITED_FONTS or not isinstance(text, str):
        return text
    for glyph, ascii_ in _GLYPH_FALLBACKS.items():
        if glyph in text:
            text = text.replace(glyph, ascii_)
    return text


def style_menu(menu, font_size=None):
    """Apply the dark theme to a classic tk.Menu (menubar or popup).

    Also scales the menu font by the screen-proportional factor: CustomTkinter's
    widget scaling does not touch native tk.Menu widgets, so without this the
    menubar text stays small on HiDPI displays while the rest of the UI scales.

    *font_size* overrides the base point size (defaults to the CTk widget font);
    the per-series dropdown popups pass MENU_FONT_SIZE for a slightly smaller
    list that matches their dropdown buttons."""
    try:
        menu.configure(
            bg=MENU_BG, fg=MENU_FG,
            activebackground=MENU_ACTIVE_BG, activeforeground=MENU_ACTIVE_FG,
            disabledforeground=MENU_DISABLED_FG,
            activeborderwidth=0, borderwidth=0, relief="flat",
        )
    except Exception:
        pass
    # Size the menu font to match CustomTkinter widget text exactly. CTk renders
    # widget fonts in PIXELS as -round(size * widget_scaling); a native tk.Menu
    # given a POINT size instead renders via Tk's point->pixel DPI, which differs
    # from CTk's on Linux/HiDPI (making menus look too big relative to the UI).
    # Use the same pixel size and CTk's own widget-scaling factor so menubar and
    # popup menus match the rest of the UI on every platform.
    try:
        try:
            theme_font = ctk.ThemeManager.theme["CTkFont"]
            base_size = font_size if font_size is not None else (theme_font.get("size", BASE_FONT_SIZE) or BASE_FONT_SIZE)
            family = theme_font.get("family")
        except Exception:
            base_size, family = (font_size if font_size is not None else BASE_FONT_SIZE), None
        # CTk's effective per-widget scaling = window DPI scaling x widget scaling.
        factor = get_scale_factor()
        try:
            from customtkinter.windows.widgets.scaling.scaling_tracker import ScalingTracker
            factor = ScalingTracker.get_widget_scaling(menu)
        except Exception:
            pass
        px = -max(6, int(round(abs(base_size) * factor)))   # negative => pixels
        menu.configure(font=(family, px))
    except Exception:
        pass

_SCALE_FACTOR = None      # screen-derived base scale (set once)
_USER_SCALE = 1.0         # user-configurable multiplier (View > UI Scale)


SHAPE_FONT_NAME = "CustomTkinter_shapes_font"


def _register_linux_shape_font():
    """Make CustomTkinter's shapes font discoverable on Linux.

    Smooth widget corners on Tk/X11 are only possible via text (Xft) rendering,
    which CustomTkinter does with a bundled shapes font. The interpreter's
    fontconfig must be able to find that font. This is environment-specific:
    a conda-shipped Tk uses conda's own fontconfig, which may not scan the
    usual user font dirs. To cover both system and conda fontconfig:

    1. Copy the font to ~/.local/share/fonts (XDG) and ~/.fonts (legacy).
    2. Write a user fontconfig config (~/.config/fontconfig/fonts.conf) that
       explicitly adds those dirs and the font's own directory — fontconfig
       (system and conda) includes this user file by default.
    3. Refresh the fontconfig cache.

    Best-effort and Linux-only (no effect on macOS/Windows)."""
    import sys
    if not sys.platform.startswith("linux"):
        return
    try:
        import os
        import shutil
        import subprocess

        ctk_fonts_dir = os.path.join(os.path.dirname(ctk.__file__), "assets", "fonts")
        font_src = os.path.join(ctk_fonts_dir, f"{SHAPE_FONT_NAME}.otf")
        if not os.path.isfile(font_src):
            return

        # Track whether we actually install anything new; fc-cache (the slow
        # part, ~1-2 s) only needs to run when something changed, so steady-state
        # launches stay fast.
        did_change = False

        xdg = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
        font_dirs = [os.path.join(xdg, "fonts"), os.path.expanduser("~/.fonts")]
        for d in font_dirs:
            try:
                os.makedirs(d, exist_ok=True)
                dest = os.path.join(d, f"{SHAPE_FONT_NAME}.otf")
                if not os.path.isfile(dest):
                    shutil.copy(font_src, dest)
                    did_change = True
            except Exception:
                pass

        # User fontconfig include — covers Tk builds (e.g. conda) whose
        # fontconfig doesn't scan the XDG font dirs by default.
        try:
            cfg_home = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
            cfg_dir = os.path.join(cfg_home, "fontconfig")
            cfg_path = os.path.join(cfg_dir, "fonts.conf")
            # Only create our own config if none exists; never clobber a
            # user-authored one.
            if not os.path.isfile(cfg_path):
                os.makedirs(cfg_dir, exist_ok=True)
                scan_dirs = font_dirs + [ctk_fonts_dir]
                dir_lines = "\n".join(f"  <dir>{d}</dir>" for d in scan_dirs)
                with open(cfg_path, "w") as fh:
                    fh.write(
                        '<?xml version="1.0"?>\n'
                        '<!DOCTYPE fontconfig SYSTEM "fonts.dtd">\n'
                        "<!-- mrid: CustomTkinter shapes font -->\n"
                        f'<fontconfig>\n{dir_lines}\n</fontconfig>\n'
                    )
                did_change = True
        except Exception:
            pass

        # Refresh the fontconfig cache only when we installed something new, so
        # the expensive fc-cache call doesn't run on every launch.
        if did_change:
            try:
                subprocess.run(["fc-cache", "-f"], check=False,
                               capture_output=True, timeout=60)
            except Exception:
                pass
    except Exception as exc:
        logger.debug(f"Could not register Linux shape font: {exc}")


def _shape_font_usable(window):
    """True if this interpreter's Tk can actually render with the shapes font.

    font.families() enumeration is unreliable across Tk builds, so resolve the
    family with Font.actual(): if Tk falls back to another family the font is
    not usable here."""
    try:
        import tkinter.font as tkfont
        probe = tkfont.Font(root=window, family=SHAPE_FONT_NAME, size=-20)
        return probe.actual("family") == SHAPE_FONT_NAME
    except Exception:
        return False


def _force_square_corners():
    """Set the CustomTkinter theme's corner radii to 0 so widgets render with
    clean square corners. Used on Linux when the anti-aliasing shapes font
    can't be loaded — far better than the blocky 'circle_shapes' rounded look.
    Must run before any widget is created."""
    widget_keys = ["CTkButton", "CTkFrame", "CTkEntry", "CTkOptionMenu",
                   "CTkComboBox", "CTkProgressBar", "CTkCheckBox", "CTkSlider",
                   "CTkSegmentedButton", "CTkTextbox", "CTkScrollableFrame",
                   "CTkScrollbar", "CTkSwitch", "CTkToplevel", "CTk"]
    for key in widget_keys:
        try:
            entry = ctk.ThemeManager.theme.get(key)
            if isinstance(entry, dict) and "corner_radius" in entry:
                entry["corner_radius"] = 0
        except Exception:
            pass


def _apply_linux_corner_rendering(window):
    """On Linux, use CustomTkinter's anti-aliased corners when this Tk can load
    the shapes font; otherwise fall back to clean square corners (the blocky
    'circle_shapes' rounded look is the worst option). Must run before any
    widget is drawn. No-op on other platforms."""
    import sys
    if not sys.platform.startswith("linux"):
        return
    try:
        from customtkinter.windows.widgets.core_rendering import DrawEngine
        if _shape_font_usable(window):
            DrawEngine.preferred_drawing_method = "font_shapes"
            logger.debug("Linux: anti-aliased (font_shapes) widget corners enabled")
        else:
            global _LIMITED_FONTS
            _LIMITED_FONTS = True
            # Draw widget decorations (dropdown arrows, checkmarks, corners) as
            # vector graphics instead of glyphs from the unavailable shapes font.
            # font_shapes would otherwise render the dropdown arrow as a literal
            # "Y" (the shapes-font code point for the arrow). Corners are kept
            # square via _force_square_corners so the un-antialiased polygon
            # corners are never visible.
            DrawEngine.preferred_drawing_method = "polygon_shapes"
            _force_square_corners()
            _use_proportional_fallback_font(window)
            logger.info(
                "Some fonts are not available in this Tk build; "
                "using square corners and limited fonts."
            )
    except Exception as exc:
        logger.debug(f"Could not configure Linux corner rendering: {exc}")


def _use_proportional_fallback_font(window):
    """Pick a proportional font this Tk can actually use, so the UI isn't stuck
    with the monospaced X core 'fixed' font. Must run before widgets are built."""
    try:
        import tkinter.font as tkfont
        available = {f.lower(): f for f in tkfont.families(window)}
        # Prefer a proportional sans-serif; fall back through common X core names.
        for candidate in ("helvetica", "nimbus sans", "luxi sans",
                           "lucida", "times", "new century schoolbook"):
            if candidate in available:
                ctk.ThemeManager.theme["CTkFont"]["family"] = available[candidate]
                logger.debug(f"Limited-font fallback UI font: {available[candidate]}")
                return
    except Exception:
        pass


# ── Tk object finalizers run on the main thread only ───────────────────────
#
# Tk variables, fonts and images release their Tcl counterpart in __del__. When
# one sits in a reference cycle, Python's cyclic garbage collector frees it, and
# that can happen in any thread. A Tcl call from a background thread waits for
# the main thread to service it; if the main thread is at that moment waiting on
# the background thread (e.g. in Thread.start(), which waits for the new thread
# to begin), neither can proceed and the app hangs. So off the main thread these
# finalizers are queued instead, and the main thread runs them from the event
# loop shortly after.
#
# A process forked from the app (e.g. a multiprocessing worker) inherits these
# objects but not a working Tcl: its call would wait forever for a Tcl thread
# that does not exist there. In a forked process they are dropped without
# touching Tcl; the parent still owns and frees the real resources.

_deferred_finalizers = collections.deque()
_finalizer_guard_installed = False
_tcl_owner_pid = None


def _main_thread_finalizer(original):
    def __del__(self):
        if os.getpid() != _tcl_owner_pid:
            return   # forked process: never call the parent's Tcl
        # get_ident(), not current_thread(): this can run while a thread is
        # still starting, before threading has registered it.
        if threading.get_ident() == threading.main_thread().ident:
            original(self)
        else:
            _deferred_finalizers.append((original, self))   # finalized later
    __del__.__wrapped__ = original
    return __del__


def _run_deferred_finalizers(root):
    while _deferred_finalizers:
        original, obj = _deferred_finalizers.popleft()
        try:
            original(obj)
        except Exception:
            pass
    try:
        root.after(500, _run_deferred_finalizers, root)
    except Exception:
        pass   # root destroyed


def guard_tk_finalizers(root):
    """Make Tk variables, fonts and images release their Tcl resources on the
    main thread only, and never in a forked process (see the note above). Call once with the application's
    root window; later calls are no-ops."""
    global _finalizer_guard_installed, _tcl_owner_pid
    if _finalizer_guard_installed:
        return
    _tcl_owner_pid = os.getpid()
    classes = [tk.Variable, tk.Image, tkinter.font.Font]
    try:
        from PIL import ImageTk
        classes += [ImageTk.PhotoImage, ImageTk.BitmapImage]
    except Exception:
        pass
    for cls in classes:
        original = cls.__dict__.get("__del__")
        if original is not None and not hasattr(original, "__wrapped__"):
            cls.__del__ = _main_thread_finalizer(original)
    _finalizer_guard_installed = True
    root.after(500, _run_deferred_finalizers, root)


def init_appearance():
    """Apply the global dark theme. Call once before creating any window."""
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("dark-blue")
    # Nudge the default widget font up a touch so the main UI (paths, buttons,
    # labels) reads comfortably; per-series dropdowns use the smaller
    # MENU_FONT_SIZE explicitly.
    try:
        ctk.ThemeManager.theme["CTkFont"]["size"] = BASE_FONT_SIZE
    except Exception:
        pass
    _register_linux_shape_font()


def init_scaling(window):
    """
    Compute the screen-proportional base scale factor from the screen size and
    apply the effective scale (base x user multiplier) to all CustomTkinter
    widgets, fonts, and window geometry. Call once on the root window.
    """
    global _SCALE_FACTOR
    # Choose the corner draw method now that a Tk window exists (before any
    # widget is built) so it can check whether the shapes font is loadable.
    _apply_linux_corner_rendering(window)
    if _SCALE_FACTOR is None:
        try:
            screen_w = window.winfo_screenwidth()
            screen_h = window.winfo_screenheight()
            scale = min(screen_w / BASE_SCREEN_W, screen_h / BASE_SCREEN_H)
            scale = max(0.6, min(scale, 3.0))
        except Exception:
            scale = 1.0
        _SCALE_FACTOR = scale
    _apply_ctk_scaling()
    return get_scale_factor()


def _apply_ctk_scaling():
    """Push the current effective scale into CustomTkinter. Calling this at
    runtime rescales all existing CTk widgets and windows live."""
    try:
        eff = get_scale_factor()
        ctk.set_widget_scaling(eff)
        ctk.set_window_scaling(eff)
    except Exception:
        logger.debug("Could not apply CustomTkinter scaling")


def get_scale_factor():
    """Effective UI scale = screen-derived base x user multiplier (clamped)."""
    base = _SCALE_FACTOR if _SCALE_FACTOR is not None else 1.0
    return max(0.4, min(base * _USER_SCALE, 4.0))


def get_user_scale():
    """The user-configurable scale multiplier (1.0 = screen default)."""
    return _USER_SCALE


def set_user_scale(factor):
    """Set the user scale multiplier, apply it live to all CTk widgets, and
    return the resulting effective scale factor."""
    global _USER_SCALE
    try:
        factor = float(factor)
    except (TypeError, ValueError):
        factor = 1.0
    _USER_SCALE = max(USER_SCALE_MIN, min(factor, USER_SCALE_MAX))
    _apply_ctk_scaling()
    return get_scale_factor()


def exempt_window_from_scaling(window):
    """Stop CustomTkinter from rescaling *window* (and its widgets) when the
    global scale changes later. Used by the UI-scale dialog so it keeps a fixed
    size while live-previewing scale changes on the rest of the app.

    Only the live-update registry is touched (not the DPI table), so CTk's other
    lookups keep working."""
    try:
        from customtkinter.windows.widgets.scaling.scaling_tracker import ScalingTracker
        ScalingTracker.window_widgets_dict.pop(window, None)
    except Exception:
        logger.debug("Could not exempt window from CustomTkinter scaling")


def scale_value(value):
    """Scale a raw pixel value (pad, offset, image size) by the screen factor.

    Use only for values CustomTkinter does not scale itself (pack/grid padding,
    PIL image sizes, window positions). Widget sizes and fonts passed to CTk
    widgets are scaled automatically and must NOT go through this."""
    return int(round(value * get_scale_factor()))


def scale_thumbnail(value):
    """Scale a thumbnail pixel size by the screen factor and the
    user-configurable THUMBNAIL_SCALE_FACTOR (read live from config)."""
    try:
        tsf = config.THUMBNAIL_SCALE_FACTOR
    except Exception:
        tsf = 1.0
    return int(round(value * get_scale_factor() * tsf))


# Size of Tk's Linux file dialog at UI scale 1.0; it is multiplied by the scale.
FILE_DIALOG_SIZE = (720, 480)


def _pin_file_dialog_size(parent):
    """Give the Linux Tk file/directory dialog a fixed size once it appears.

    Left alone, the dialog sizes itself to its contents, so its width follows
    the length of the current path and its buttons move while browsing. A
    window with an explicit geometry keeps it, while the user can still resize
    it. The dialog is created and shown before it waits for the user, so this
    runs from the event loop while it is open."""
    try:
        master = parent if parent is not None else tk._default_root
        if master is None:
            return
        prefix = "" if str(master) == "." else str(master)
    except Exception:
        return
    names = (f"{prefix}.__tk_choosedir", f"{prefix}.__tk_filedialog")
    tries = [0]

    def apply():
        try:
            for w in names:
                if (master.tk.getboolean(master.tk.call("winfo", "exists", w))
                        and master.tk.call("wm", "state", w) == "normal"):
                    break
            else:
                tries[0] += 1
                if tries[0] < 100:
                    master.after(20, apply)
                return
            scale = get_scale_factor()
            screen_w, screen_h = master.winfo_screenwidth(), master.winfo_screenheight()
            width = min(int(FILE_DIALOG_SIZE[0] * scale), int(screen_w * 0.9))
            req_h = int(master.tk.call("winfo", "reqheight", w))
            height = min(max(int(FILE_DIALOG_SIZE[1] * scale), req_h), int(screen_h * 0.9))
            # Centre over the window that opened it, kept on screen
            top = master.winfo_toplevel()
            x = top.winfo_rootx() + (top.winfo_width() - width) // 2
            y = top.winfo_rooty() + (top.winfo_height() - height) // 2
            x = max(0, min(x, screen_w - width))
            y = max(0, min(y, screen_h - height))
            master.tk.call("wm", "geometry", w, f"{width}x{height}+{x}+{y}")
            # The file list's font (see _scale_file_dialog_fonts); relist the
            # folder so the entries are drawn with it
            if "MridFileDialogIconFont" in _file_dialog_font_objects:
                icons = f"{w}.contents.icons"
                if str(master.tk.call(icons, "cget", "-font")) != "MridFileDialogIconFont":
                    master.tk.call(icons, "configure", "-font", "MridFileDialogIconFont")
                    master.tk.call("::tk::dialog::file::UpdateWhenIdle", w)
        except Exception:
            pass

    master.after(0, apply)


# Fonts of the Linux Tk file dialog, scaled from Tk's defaults: {name: base font}
_FILE_DIALOG_FONTS = {"MridFileDialogFont": "TkDefaultFont",
                      "MridFileDialogTextFont": "TkTextFont",
                      "MridFileDialogIconFont": "TkIconFont"}
_file_dialog_font_objects = {}


def _scale_file_dialog_fonts(master, scale):
    """Give Tk's Linux file/directory dialog its own fonts, scaled for the display.

    The dialog is built from ttk widgets that use Tk's shared default fonts.
    Enlarging those shared fonts instead would make Tk re-measure every widget
    in the app, so the main window would briefly resize and stall each time a
    dialog closes. Here the option database gives just the dialog's widgets
    styles and fonts of their own when the dialog is built; the file list,
    which does not read the option database, gets its font once the dialog is
    shown (see _pin_file_dialog_size)."""
    import tkinter.font as tkfont
    from tkinter import ttk
    for name, base in _FILE_DIALOG_FONTS.items():
        base_font = tkfont.nametofont(base, root=master)
        size = base_font.cget("size") or 10
        sign = -1 if size < 0 else 1
        scaled = sign * max(8, int(round(abs(size) * scale)))
        font = _file_dialog_font_objects.get(name)
        if font is None:
            spec = base_font.actual()
            spec["size"] = scaled
            # Kept referenced: a named font is deleted with its Font object
            _file_dialog_font_objects[name] = tkfont.Font(root=master, name=name, **spec)
        elif font.cget("size") != scaled:
            font.configure(size=scaled)   # only when the UI scale changed
    style = ttk.Style(master)
    for dialog in ("__tk_choosedir", "__tk_filedialog"):
        for cls in ("TLabel", "TButton", "TMenubutton", "TCheckbutton"):
            style.configure(f"MridFileDialog.{cls}", font="MridFileDialogFont")
            master.option_add(f"*{dialog}*{cls}.style", f"MridFileDialog.{cls}")
        master.option_add(f"*{dialog}*TEntry.font", "MridFileDialogTextFont")


def run_scaled_file_dialog(dialog_func, **kwargs):
    """Run a tkinter.filedialog function with display-friendly sizing on Linux.

    macOS and Windows use native file choosers that already honor the display,
    but on Linux tkinter falls back to a pure-Tk dialog that ignores
    CustomTkinter's scaling and sizes itself to its contents. There, give the
    dialog a fixed size for the display (so it does not change width with the
    current path) and, on HiDPI screens, fonts of its own scaled by the UI
    scale so its text is legible. Elsewhere, just call the dialog unchanged."""
    if not sys.platform.startswith("linux"):
        return dialog_func(**kwargs)

    parent = kwargs.get("parent")
    _pin_file_dialog_size(parent)
    scale = get_scale_factor()
    if scale > 1.05:
        try:
            _scale_file_dialog_fonts(parent if parent is not None else tk._default_root, scale)
        except Exception as e:
            logger.debug(f"Could not scale the file dialog fonts: {e}")
    return dialog_func(**kwargs)


def cascade(window, parent=None, step=CASCADE_STEP):
    """
    Place *window* at a fixed offset below-right of *parent* (or of the screen
    origin when no parent is given), clamped to the screen. Every child window
    goes through this, so the window layout is the same on every run.
    """
    try:
        window.update_idletasks()
        offset = scale_value(step)
        if parent is not None and parent.winfo_exists():
            x = parent.winfo_rootx() + offset
            y = parent.winfo_rooty() + offset
        else:
            x = offset
            y = offset
        screen_w = window.winfo_screenwidth()
        screen_h = window.winfo_screenheight()
        x = max(0, min(x, screen_w - offset * 2))
        y = max(0, min(y, screen_h - offset * 2))
        # wm_geometry bypasses CTk geometry scaling (these are real pixels)
        window.wm_geometry(f"+{x}+{y}")
    except Exception:
        pass


def place_main_window(window):
    """Size the main window to its content and place it deterministically.

    Call at the end of building the window's widgets (before mainloop): CTk
    applies a fixed 600x500 default geometry at creation, which would otherwise
    clip wide content and leave empty space below short content.

    Setting the measured content size here — synchronously, before the window
    is first mapped — makes it appear directly at the right size, instead of
    the default size visibly resizing into place a frame later."""
    try:
        window.update_idletasks()
        # winfo_reqwidth/reqheight are in real pixels, but CTk's geometry()
        # works in logical units and multiplies by its window scaling, so divide
        # the requirement by the scale factor.
        scale = get_scale_factor() or 1.0
        logical_w = int(round(window.winfo_reqwidth() / scale))
        logical_h = int(round(window.winfo_reqheight() / scale))
        x = int(window.winfo_screenwidth() * 0.05)
        y = int(window.winfo_screenheight() * 0.07)
        # CTk caps maxsize at its 600x500 default for ~1s after a scaling change,
        # which would clip a wider window — lift the cap to the screen size.
        window.maxsize(int(window.winfo_screenwidth() / scale),
                       int(window.winfo_screenheight() / scale))
        # Pin minsize to the content size: the control row is never clipped, even
        # if the user shrinks the window.
        window.minsize(logical_w, logical_h)
        # Set the explicit size+position once so the window appears at the right
        # size immediately (no default-size flash)...
        window.geometry(f"{logical_w}x{logical_h}+{x}+{y}")
        window.update_idletasks()
        # ...then hand sizing back to the content so the window still grows when
        # the progress bar is added during a run (an explicit WxH alone would
        # freeze it). Re-assert the position, which wm_geometry("") clears.
        window.wm_geometry("")
        window.wm_geometry(f"+{x}+{y}")
        window.update_idletasks()
    except Exception:
        pass


class ThemedProgressBar(ctk.CTkProgressBar):
    """
    CTkProgressBar with a ttk.Progressbar-compatible API so existing call
    sites (config/[]/start/stop with maximum+value semantics) keep working.
    """

    def __init__(self, master, orient="horizontal", length=None,
                 mode="determinate", maximum=100, value=0, **kwargs):
        if length is not None:
            kwargs.setdefault("width", length)
        super().__init__(master, orientation=orient, **kwargs)
        self._maximum = max(1, maximum)
        self._mode = mode
        super().configure(mode=("indeterminate" if mode == "indeterminate" else "determinate"))
        self._set_fraction(value)

    def _set_fraction(self, value):
        try:
            self.set(max(0.0, min(1.0, value / self._maximum)))
        except Exception:
            pass

    def configure(self, require_redraw=False, **kwargs):
        if "orient" in kwargs:
            kwargs["orientation"] = kwargs.pop("orient")
        if "length" in kwargs:
            kwargs["width"] = kwargs.pop("length")
        maximum = kwargs.pop("maximum", None)
        value = kwargs.pop("value", None)
        mode = kwargs.pop("mode", None)
        if mode is not None:
            self._mode = mode
            kwargs["mode"] = mode
            if mode == "determinate":
                try:
                    super().stop()
                except Exception:
                    pass
        if kwargs:
            super().configure(require_redraw=require_redraw, **kwargs)
        if maximum is not None:
            self._maximum = max(1, maximum)
        if value is not None:
            self._set_fraction(value)

    config = configure

    def start(self, interval=None):
        """Begin indeterminate animation (interval accepted for ttk compat)."""
        self._mode = "indeterminate"
        try:
            super().configure(mode="indeterminate")
            super().start()
        except Exception:
            pass

    def stop(self):
        try:
            super().stop()
        except Exception:
            pass

    def __setitem__(self, key, value):
        if key == "value":
            self._set_fraction(value)
        elif key == "maximum":
            self._maximum = max(1, value)
        else:
            self.configure(**{key: value})

    def __getitem__(self, key):
        if key == "value":
            return self.get() * self._maximum
        if key == "maximum":
            return self._maximum
        return self.cget(key)


class TitledFrame(ctk.CTkFrame):
    """CTkFrame with a bold title row — replacement for tk.LabelFrame.

    Add child widgets to ``.content`` (a transparent inner CTkFrame)."""

    def __init__(self, master, title="", **kwargs):
        super().__init__(master, **kwargs)
        self.title_label = ctk.CTkLabel(self, text=title,
                                        font=ctk.CTkFont(size=13, weight="bold"),
                                        anchor="w")
        self.title_label.pack(fill="x", padx=scale_value(12), pady=(scale_value(8), 0))
        self.content = ctk.CTkFrame(self, fg_color="transparent")
        self.content.pack(fill="both", expand=True,
                          padx=scale_value(10), pady=scale_value(8))

    def set_title_color(self, color):
        try:
            self.title_label.configure(text_color=color)
        except Exception:
            pass
