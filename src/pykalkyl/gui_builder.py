"""Script generator for the desktop GUI builder.

A builder script is an ordinary Python file that defines one window class
derived from ``tkinter.Tk``. The builder owns two regions of that file: a
marked block inside the class (``__init__``, ``_build_ui`` and ``run``) and the
layout data at the end of the file. Everything else, above all the callback
methods, belongs to the user and is never removed. ``generate`` rewrites the
owned regions, renames references when widgets or callbacks are renamed and
appends stubs for new callbacks.
"""

import ast
import hashlib
import io
import json
import keyword
import re
import tokenize

LAYOUT_VERSION = 1
BEGIN = "# >>> pykalkyl-gui: generated code, edits inside this block are replaced"
END = "# <<< pykalkyl-gui"
LAYOUT_BEGIN = "# >>> pykalkyl-gui-layout: builder data, do not edit"
LAYOUT_END = "# <<< pykalkyl-gui-layout"
_BEGIN_PREFIX = "# >>> pykalkyl-gui:"
_LAYOUT_PREFIX = "# >>> pykalkyl-gui-layout"

# Content area of containers relative to the container's own frame. The
# builder draws pages and groups with the same insets.
GROUP_INSET = (0, 0, 0, 0)
TABS_INSET = (4, 32, 4, 4)

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_DERIVED = ("var", "ax", "figure", "canvas", "toolbar")
_RESERVED = {"setup", "run"}


class GuiScriptError(ValueError):
    """The script or the layout cannot be processed; the file stays unchanged."""

    def __init__(self, message, line=None):
        super().__init__(message if line is None else f"line {line}: {message}")
        self.message = message
        self.line = line


def _prop(name, kind, default, label=None, choices=None):
    entry = {"name": name, "kind": kind, "default": default, "label": label or name.replace("_", " ").capitalize()}
    if choices:
        entry["choices"] = list(choices)
    return entry


def _event(name, kind, label):
    return {"name": name, "kind": kind, "label": label}


_ORIENT = ("horizontal", "vertical")

WIDGETS = [
    {"type": "Label", "label": "Label", "category": "Controls", "prefix": "lbl", "size": [80, 22],
     "props": [_prop("text", "text", "Label"), _prop("align", "choice", "left", choices=("left", "center", "right"))],
     "events": []},
    {"type": "Button", "label": "Button", "category": "Controls", "prefix": "btn", "size": [96, 28],
     "props": [_prop("text", "text", "Button")],
     "events": [_event("click", "command", "Clicked")]},
    {"type": "Checkbox", "label": "Check Box", "category": "Controls", "prefix": "chk", "size": [120, 22],
     "props": [_prop("text", "text", "Option"), _prop("checked", "bool", False)],
     "events": [_event("toggled", "command", "Toggled")]},
    {"type": "Radio", "label": "Radio Button", "category": "Controls", "prefix": "rad", "size": [120, 22],
     "props": [_prop("text", "text", "Choice"), _prop("group", "text", "choice"), _prop("value", "text", ""),
               _prop("selected", "bool", False)],
     "events": [_event("selected", "command", "Selected")]},
    {"type": "Slider", "label": "Slider", "category": "Controls", "prefix": "sld", "size": [160, 26],
     "props": [_prop("minimum", "number", 0), _prop("maximum", "number", 100), _prop("value", "number", 50),
               _prop("orientation", "choice", "horizontal", choices=_ORIENT)],
     "events": [_event("changed", "command", "Value changed")]},
    {"type": "Entry", "label": "Text Field", "category": "Input", "prefix": "txt", "size": [140, 26],
     "props": [_prop("value", "text", "")],
     "events": [_event("changed", "command", "Text changed"), _event("return", "bind", "Return pressed")]},
    {"type": "Spinbox", "label": "Number Field", "category": "Input", "prefix": "num", "size": [100, 26],
     "props": [_prop("value", "number", 0), _prop("minimum", "number", 0), _prop("maximum", "number", 100),
               _prop("step", "number", 1)],
     "events": [_event("changed", "command", "Arrow clicked"), _event("return", "bind", "Return pressed")]},
    {"type": "Dropdown", "label": "Drop-down", "category": "Input", "prefix": "cmb", "size": [140, 26],
     "props": [_prop("items", "list", "One, Two, Three"), _prop("value", "text", "One"),
               _prop("editable", "bool", False)],
     "events": [_event("selected", "bind", "Item selected")]},
    {"type": "TextArea", "label": "Text Area", "category": "Input", "prefix": "txa", "size": [220, 120],
     "props": [_prop("text", "text", ""), _prop("wrap", "bool", True)],
     "events": []},
    {"type": "ListBox", "label": "List", "category": "Lists", "prefix": "lst", "size": [140, 120],
     "props": [_prop("items", "list", "First, Second, Third"), _prop("multiple", "bool", False)],
     "events": [_event("selected", "bind", "Selection changed"), _event("double_click", "bind", "Double-clicked")]},
    {"type": "Table", "label": "Table", "category": "Lists", "prefix": "tbl", "size": [260, 140],
     "props": [_prop("columns", "list", "Name, Value")],
     "events": [_event("selected", "bind", "Selection changed"), _event("double_click", "bind", "Double-clicked")]},
    {"type": "ProgressBar", "label": "Progress Bar", "category": "Indicators", "prefix": "prg", "size": [160, 18],
     "props": [_prop("value", "number", 0), _prop("maximum", "number", 100),
               _prop("mode", "choice", "determinate", choices=("determinate", "indeterminate"))],
     "events": []},
    {"type": "Separator", "label": "Separator", "category": "Indicators", "prefix": "sep", "size": [160, 2],
     "props": [_prop("orientation", "choice", "horizontal", choices=_ORIENT)],
     "events": []},
    {"type": "Group", "label": "Group Box", "category": "Containers", "prefix": "grp", "size": [220, 140],
     "container": True, "inset": list(GROUP_INSET),
     "props": [_prop("text", "text", "Group")],
     "events": []},
    {"type": "Tabs", "label": "Tabs", "category": "Containers", "prefix": "tabs", "size": [300, 200],
     "container": True, "inset": list(TABS_INSET),
     "props": [_prop("pages", "list", "Page 1, Page 2")],
     "events": [_event("changed", "bind", "Page changed")]},
    {"type": "Canvas", "label": "Canvas", "category": "Graphics", "prefix": "cnv", "size": [200, 140],
     "props": [_prop("background", "text", "white")],
     "events": [_event("click", "bind", "Clicked")]},
    {"type": "Plot", "label": "Plot", "category": "Graphics", "prefix": "plot", "size": [320, 240],
     "props": [_prop("title", "text", ""), _prop("xlabel", "text", "", label="X label"),
               _prop("ylabel", "text", "", label="Y label"), _prop("grid", "bool", True),
               _prop("toolbar", "bool", True)],
     "events": []},
]
SPECS = {spec["type"]: spec for spec in WIDGETS}
WINDOW_EVENTS = [_event("start", "command", "Window built"), _event("close", "command", "Close requested")]


def library():
    """Widget catalogue for the builder palette and inspector."""
    return {"widgets": WIDGETS, "window_events": WINDOW_EVENTS, "version": LAYOUT_VERSION}


# Layout normalisation

def _bool(value):
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _number(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise GuiScriptError(f"{name} must be a number, not {value!r}") from None
    if number != number or number in (float("inf"), float("-inf")):
        raise GuiScriptError(f"{name} must be finite")
    return int(number) if number.is_integer() else number


def _items(value):
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _int(value, name, minimum=None):
    number = _number(value, name)
    if not isinstance(number, int):
        number = round(number)
    if minimum is not None and number < minimum:
        raise GuiScriptError(f"{name} must be at least {minimum}")
    return number


def _check_name(name, what, taken):
    if not isinstance(name, str) or not _IDENTIFIER.match(name) or keyword.iskeyword(name):
        raise GuiScriptError(f"{what} {name!r} is not a valid Python name")
    if name.startswith("_") or name in _RESERVED or _tk_attribute(name):
        raise GuiScriptError(f"{what} {name!r} is reserved; choose another name")
    if name in taken:
        raise GuiScriptError(f"{what} {name!r} is used twice")
    taken.add(name)


def _tk_attribute(name):
    import tkinter

    return hasattr(tkinter.Tk, name)


def normalize(layout):
    """Return a canonical copy of `layout` with defaults filled in, or raise GuiScriptError."""
    if not isinstance(layout, dict):
        raise GuiScriptError("The layout must be an object")
    version = layout.get("version", LAYOUT_VERSION)
    if version != LAYOUT_VERSION:
        raise GuiScriptError(f"Unsupported layout version {version!r}")
    class_name = layout.get("class", "App")
    if not isinstance(class_name, str) or not _IDENTIFIER.match(class_name) or keyword.iskeyword(class_name):
        raise GuiScriptError(f"Class name {class_name!r} is not a valid Python name")
    window_events = layout.get("events") or {}
    if not isinstance(window_events, dict):
        raise GuiScriptError("Window events must be an object")
    result = {
        "version": LAYOUT_VERSION,
        "class": class_name,
        "title": str(layout.get("title", class_name)),
        "width": _int(layout.get("width", 480), "Window width", 40),
        "height": _int(layout.get("height", 320), "Window height", 40),
        "resizable": _bool(layout.get("resizable", True)),
        "events": {},
        "widgets": [],
    }
    for event in WINDOW_EVENTS:
        callback = window_events.get(event["name"], "")
        if callback:
            result["events"][event["name"]] = callback
    names = set()
    widgets = layout.get("widgets") or []
    if not isinstance(widgets, list):
        raise GuiScriptError("Widgets must be an array")
    for raw in widgets:
        if not isinstance(raw, dict):
            raise GuiScriptError("Each widget must be an object")
        kind = raw.get("type")
        spec = SPECS.get(kind)
        if spec is None:
            raise GuiScriptError(f"Unknown widget type {kind!r}")
        name = raw.get("name")
        _check_name(name, "Widget name", names)
        props = raw.get("props") or {}
        if not isinstance(props, dict):
            raise GuiScriptError(f"Properties of {name} must be an object")
        clean = {}
        for prop in spec["props"]:
            value = props.get(prop["name"], prop["default"])
            label = f"{name}.{prop['name']}"
            if prop["kind"] == "number":
                value = _number(value, label)
            elif prop["kind"] == "bool":
                value = _bool(value)
            elif prop["kind"] == "list":
                value = ", ".join(_items(value))
            elif prop["kind"] == "choice":
                value = str(value)
                if value not in prop["choices"]:
                    raise GuiScriptError(f"{label} must be one of {', '.join(prop['choices'])}")
            else:
                value = str(value)
            clean[prop["name"]] = value
        events = raw.get("events") or {}
        if not isinstance(events, dict):
            raise GuiScriptError(f"Events of {name} must be an object")
        known = {event["name"] for event in spec["events"]}
        clean_events = {}
        for event_name, callback in events.items():
            if event_name not in known:
                raise GuiScriptError(f"{kind} has no event {event_name!r}")
            if callback:
                clean_events[event_name] = callback
        anchors = "".join(letter for letter in "LRTB" if letter in str(raw.get("anchors", "LT")).upper())
        entry = {
            "name": name,
            "type": kind,
            "x": _int(raw.get("x", 0), f"{name}.x"),
            "y": _int(raw.get("y", 0), f"{name}.y"),
            "width": _int(raw.get("width", spec["size"][0]), f"{name}.width", 1),
            "height": _int(raw.get("height", spec["size"][1]), f"{name}.height", 1),
            "anchors": anchors,
            "props": clean,
            "events": clean_events,
        }
        parent = raw.get("parent") or ""
        if parent:
            entry["parent"] = str(parent)
            entry["page"] = _int(raw.get("page", 0), f"{name}.page", 0)
        result["widgets"].append(entry)
    _check_structure(result, names)
    return result


def _check_structure(layout, names):
    by_name = {widget["name"]: widget for widget in layout["widgets"]}
    for widget in layout["widgets"]:
        parent = widget.get("parent")
        if not parent:
            continue
        container = by_name.get(parent)
        if container is None or not SPECS[container["type"]].get("container"):
            raise GuiScriptError(f"{widget['name']} is placed in {parent!r}, which is not a container")
        if container["type"] == "Tabs" and widget["page"] >= max(1, len(_items(container["props"]["pages"]))):
            raise GuiScriptError(f"{widget['name']} is on page {widget['page'] + 1}, but {parent} has fewer pages")
        seen = {widget["name"]}
        while parent:
            if parent in seen:
                raise GuiScriptError(f"Containers of {widget['name']} form a cycle")
            seen.add(parent)
            parent = by_name[parent].get("parent")
    for widget in layout["widgets"]:
        group = widget["props"].get("group") if widget["type"] == "Radio" else None
        if group is not None and (not _IDENTIFIER.match(group) or keyword.iskeyword(group) or group.startswith("_")):
            raise GuiScriptError(f"Radio group {group!r} of {widget['name']} is not a valid Python name")
    # Names the generated code derives from widgets must not collide with other widgets.
    derived = {}
    for widget in layout["widgets"]:
        for attribute in _attributes(widget):
            if attribute != widget["name"] and attribute in names:
                raise GuiScriptError(f"Widget name {attribute!r} collides with an attribute of {widget['name']}")
            derived.setdefault(attribute, widget["name"])
    callbacks = set()
    for callback, _kinds in _callbacks(layout).items():
        if not isinstance(callback, str) or not _IDENTIFIER.match(callback) or keyword.iskeyword(callback):
            raise GuiScriptError(f"Callback {callback!r} is not a valid Python name")
        if callback in derived or (callback != "setup" and (_tk_attribute(callback) or callback in _RESERVED)):
            raise GuiScriptError(f"Callback {callback!r} collides with a widget or window attribute")
        if callback.startswith("_"):
            raise GuiScriptError(f"Callback {callback!r} must not start with an underscore")
        callbacks.add(callback)


def _attributes(widget):
    name = widget["name"]
    kind = widget["type"]
    result = [name]
    if kind in ("Entry", "Spinbox", "Checkbox", "Dropdown", "Slider", "ProgressBar"):
        result.append(f"{name}_var")
    elif kind == "Radio":
        result.append(f"{widget['props']['group']}_var")
    elif kind == "Plot":
        result += [f"{name}_figure", f"{name}_ax", f"{name}_canvas", f"{name}_toolbar"]
    elif kind == "Tabs":
        result += [f"{name}_page{index + 1}" for index in range(max(1, len(_items(widget["props"]["pages"]))))]
    return result


def _callbacks(layout):
    """Map callback name -> set of kinds ('command', 'bind', 'start', 'close') in layout order."""
    result = {}
    for event in WINDOW_EVENTS:
        callback = layout["events"].get(event["name"])
        if callback:
            result.setdefault(callback, set()).add(event["name"])
    for widget in layout["widgets"]:
        spec = SPECS[widget["type"]]
        for event in spec["events"]:
            callback = widget["events"].get(event["name"])
            if callback:
                result.setdefault(callback, set()).add(event["kind"])
    return result


# Code generation

def _literal(value):
    return repr(value)


def _place(widget, parent_size):
    width, height = parent_size
    anchors = widget["anchors"]
    arguments = []
    x, y, w, h = widget["x"], widget["y"], widget["width"], widget["height"]
    if "L" in anchors and "R" in anchors:
        arguments += [f"x={x}", "relwidth=1", f"width={w - width}"]
    elif "R" in anchors:
        arguments += ["relx=1", f"x={x - width}", f"width={w}"]
    else:
        arguments += [f"x={x}", f"width={w}"]
    if "T" in anchors and "B" in anchors:
        arguments += [f"y={y}", "relheight=1", f"height={h - height}"]
    elif "B" in anchors:
        arguments += ["rely=1", f"y={y - height}", f"height={h}"]
    else:
        arguments += [f"y={y}", f"height={h}"]
    return ", ".join(arguments)


def _content_size(widget):
    left, top, right, bottom = TABS_INSET if widget["type"] == "Tabs" else GROUP_INSET
    return max(1, widget["width"] - left - right), max(1, widget["height"] - top - bottom)


def _ordered(layout):
    """Widgets with every container before its children (stable otherwise)."""
    by_name = {widget["name"]: widget for widget in layout["widgets"]}
    done, order = set(), []

    def visit(widget):
        if widget["name"] in done:
            return
        parent = widget.get("parent")
        if parent:
            visit(by_name[parent])
        done.add(widget["name"])
        order.append(widget)

    for widget in layout["widgets"]:
        visit(widget)
    return order


def _widget_code(widget, layout, by_name, radio_groups):
    name = widget["name"]
    kind = widget["type"]
    props = widget["props"]
    events = widget["events"]
    me = f"self.{name}"
    parent = widget.get("parent")
    if not parent:
        master, size = "self", (layout["width"], layout["height"])
    else:
        container = by_name[parent]
        size = _content_size(container)
        master = f"self.{parent}_page{widget['page'] + 1}" if container["type"] == "Tabs" else f"self.{parent}"
    lines = []

    def command(event):
        callback = events.get(event)
        return f", command=self.{callback}" if callback else ""

    def bind(event, sequence, target=me):
        callback = events.get(event)
        if callback:
            lines.append(f"{target}.bind({sequence!r}, self.{callback})")

    if kind == "Label":
        anchor = {"left": "w", "center": "center", "right": "e"}[props["align"]]
        lines.append(f"{me} = ttk.Label({master}, text={_literal(props['text'])}, anchor={anchor!r})")
    elif kind == "Button":
        lines.append(f"{me} = ttk.Button({master}, text={_literal(props['text'])}{command('click')})")
    elif kind == "Checkbox":
        lines.append(f"{me}_var = tk.BooleanVar(self, value={props['checked']!r})")
        lines.append(f"{me} = ttk.Checkbutton({master}, text={_literal(props['text'])}, "
                     f"variable={me}_var{command('toggled')})")
    elif kind == "Radio":
        group = props["group"]
        value = props["value"] or name
        if group not in radio_groups:
            radio_groups.add(group)
            selected = next((other["props"]["value"] or other["name"] for other in layout["widgets"]
                             if other["type"] == "Radio" and other["props"]["group"] == group
                             and other["props"]["selected"]), "")
            lines.append(f"self.{group}_var = tk.StringVar(self, value={_literal(selected)})")
        lines.append(f"{me} = ttk.Radiobutton({master}, text={_literal(props['text'])}, value={_literal(value)}, "
                     f"variable=self.{group}_var{command('selected')})")
    elif kind == "Slider":
        lines.append(f"{me}_var = tk.DoubleVar(self, value={props['value']!r})")
        callback = events.get("changed")
        handler = f", command=lambda _value: self.{callback}()" if callback else ""
        lines.append(f"{me} = ttk.Scale({master}, from_={props['minimum']!r}, to={props['maximum']!r}, "
                     f"orient={props['orientation']!r}, variable={me}_var{handler})")
    elif kind == "Entry":
        lines.append(f"{me}_var = tk.StringVar(self, value={_literal(props['value'])})")
        lines.append(f"{me} = ttk.Entry({master}, textvariable={me}_var)")
        callback = events.get("changed")
        if callback:
            lines.append(f"{me}_var.trace_add('write', lambda *_args: self.{callback}())")
        bind("return", "<Return>")
    elif kind == "Spinbox":
        lines.append(f"{me}_var = tk.DoubleVar(self, value={props['value']!r})")
        lines.append(f"{me} = ttk.Spinbox({master}, from_={props['minimum']!r}, to={props['maximum']!r}, "
                     f"increment={props['step']!r}, textvariable={me}_var{command('changed')})")
        bind("return", "<Return>")
    elif kind == "Dropdown":
        state = "normal" if props["editable"] else "readonly"
        lines.append(f"{me}_var = tk.StringVar(self, value={_literal(props['value'])})")
        lines.append(f"{me} = ttk.Combobox({master}, textvariable={me}_var, "
                     f"values={tuple(_items(props['items']))!r}, state={state!r})")
        bind("selected", "<<ComboboxSelected>>")
    elif kind == "TextArea":
        wrap = "word" if props["wrap"] else "none"
        lines.append(f"{me} = tk.Text({master}, wrap={wrap!r}, undo=True)")
        if props["text"]:
            lines.append(f"{me}.insert('1.0', {_literal(props['text'])})")
    elif kind == "ListBox":
        mode = "extended" if props["multiple"] else "browse"
        lines.append(f"{me} = tk.Listbox({master}, selectmode={mode!r}, exportselection=False)")
        items = tuple(_items(props["items"]))
        if items:
            lines.append(f"{me}.insert(tk.END, *{items!r})")
        bind("selected", "<<ListboxSelect>>")
        bind("double_click", "<Double-Button-1>")
    elif kind == "Table":
        columns = tuple(_items(props["columns"])) or ("Value",)
        lines.append(f"{me} = ttk.Treeview({master}, columns={columns!r}, show='headings')")
        lines.append(f"for column in {me}['columns']:")
        lines.append(f"    {me}.heading(column, text=column)")
        bind("selected", "<<TreeviewSelect>>")
        bind("double_click", "<Double-Button-1>")
    elif kind == "ProgressBar":
        lines.append(f"{me}_var = tk.DoubleVar(self, value={props['value']!r})")
        lines.append(f"{me} = ttk.Progressbar({master}, maximum={props['maximum']!r}, mode={props['mode']!r}, "
                     f"variable={me}_var)")
    elif kind == "Separator":
        lines.append(f"{me} = ttk.Separator({master}, orient={props['orientation']!r})")
    elif kind == "Group":
        lines.append(f"{me} = ttk.Labelframe({master}, text={_literal(props['text'])})")
    elif kind == "Tabs":
        lines.append(f"{me} = ttk.Notebook({master})")
        pages = _items(props["pages"]) or ["Page 1"]
        for index, page in enumerate(pages, 1):
            lines.append(f"{me}_page{index} = ttk.Frame({me})")
            lines.append(f"{me}.add({me}_page{index}, text={_literal(page)})")
        bind("changed", "<<NotebookTabChanged>>")
    elif kind == "Canvas":
        lines.append(f"{me} = tk.Canvas({master}, background={_literal(props['background'])}, "
                     f"highlightthickness=0)")
        bind("click", "<Button-1>")
    elif kind == "Plot":
        lines.append(f"{me} = ttk.Frame({master})")
        lines.append(f"{me}_figure = Figure(figsize=({widget['width'] / 100!r}, {widget['height'] / 100!r}), "
                     f"dpi=100, layout='tight')")
        lines.append(f"{me}_ax = {me}_figure.add_subplot()")
        for prop, method in (("title", "set_title"), ("xlabel", "set_xlabel"), ("ylabel", "set_ylabel")):
            if props[prop]:
                lines.append(f"{me}_ax.{method}({_literal(props[prop])})")
        if props["grid"]:
            lines.append(f"{me}_ax.grid(True)")
        lines.append(f"{me}_canvas = FigureCanvasTkAgg({me}_figure, master={me})")
        if props["toolbar"]:
            lines.append(f"{me}_toolbar = NavigationToolbar2Tk({me}_canvas, {me}, pack_toolbar=False)")
            lines.append(f"{me}_toolbar.pack(side=tk.BOTTOM, fill=tk.X)")
        else:
            lines.append(f"{me}_toolbar = None")
        lines.append(f"{me}_canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)")
    lines.append(f"{me}.place({_place(widget, size)})")
    return lines


def _region_lines(layout):
    """Generated class members, indented by one level relative to the class body."""
    by_name = {widget["name"]: widget for widget in layout["widgets"]}
    body = []
    start = layout["events"].get("start")
    body += ["def __init__(self):", "    super().__init__()", "    self._build_ui()"]
    if start:
        body.append(f"    self.{start}()")
    body += ["", "def _build_ui(self):"]
    build = [f"self.title({_literal(layout['title'])})",
             f"self.geometry('{layout['width']}x{layout['height']}')"]
    if not layout["resizable"]:
        build.append("self.resizable(False, False)")
    close = layout["events"].get("close")
    if close:
        build.append(f"self.protocol('WM_DELETE_WINDOW', self.{close})")
    if any(widget["type"] == "Plot" for widget in layout["widgets"]):
        build[:0] = ["from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk",
                     "from matplotlib.figure import Figure", ""]
    radio_groups = set()
    for widget in _ordered(layout):
        build.append("")
        build.append(f"# {widget['name']} ({SPECS[widget['type']]['label']})")
        build += _widget_code(widget, layout, by_name, radio_groups)
    body += [f"    {line}" if line else "" for line in build]
    body += ["", "def run(self):",
             '    """Show the window; inside PyKalkyl the console stays usable while it is open."""',
             "    try:",
             "        from pykalkyl.gui_host import run_app",
             "    except ImportError:",
             "        self.mainloop()",
             "    else:",
             "        run_app(self)"]
    return body


def _indent(lines, prefix):
    return [f"{prefix}{line}" if line else "" for line in lines]


def _checksum(lines):
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


def _layout_lines(layout, checksum):
    data = dict(layout)
    data["checksum"] = checksum
    text = json.dumps(data, indent=1, ensure_ascii=False)
    return [LAYOUT_BEGIN] + [f"# {line}" for line in text.splitlines()] + [LAYOUT_END]


def _stub_lines(callback, kinds, layout):
    description = _describe(callback, layout)
    if "bind" in kinds:
        signature = f"def {callback}(self, event=None):"
    else:
        signature = f"def {callback}(self):"
    lines = [signature, f'    """{description}"""']
    if "close" in kinds:
        lines.append("    self.destroy()")
    else:
        lines.append("    pass")
    return lines


def _describe(callback, layout):
    uses = []
    for event in WINDOW_EVENTS:
        if layout["events"].get(event["name"]) == callback:
            uses.append(f"Window: {event['label'].lower()}")
    for widget in layout["widgets"]:
        for event in SPECS[widget["type"]]["events"]:
            if widget["events"].get(event["name"]) == callback:
                uses.append(f"{widget['name']}: {event['label'].lower()}")
    return "; ".join(uses) + "." if uses else "Callback."


def _template(layout):
    region = _region_lines(layout)
    indent = "    "
    lines = [f'"""{layout["title"]}', "",
             "Window class created with the PyKalkyl GUI Builder. The builder only",
             "rewrites the marked block and the layout data at the end of this file;",
             'write your own code in the callback methods."""', "",
             "import tkinter as tk",
             "from tkinter import ttk", "", "",
             f"class {layout['class']}(tk.Tk):",
             f"{indent}{BEGIN}"]
    lines += _indent(region, indent)
    lines.append(f"{indent}{END}")
    for callback, kinds in _callbacks(layout).items():
        lines.append("")
        lines += _indent(_stub_lines(callback, kinds, layout), indent)
    lines += ["", "", 'if __name__ == "__main__":', f"    app = {layout['class']}()", "    app.run()", ""]
    lines += _layout_lines(layout, _checksum(_indent(region, indent)))
    return "\n".join(lines) + "\n"


# Reading an existing script

def is_gui_script(source):
    return any(line.startswith(_LAYOUT_PREFIX) for line in source.splitlines())


def _find_layout(lines):
    starts = [index for index, line in enumerate(lines) if line.startswith(_LAYOUT_PREFIX)]
    if not starts:
        raise GuiScriptError("The script has no GUI builder layout block")
    if len(starts) > 1:
        raise GuiScriptError("The script contains more than one layout block", starts[1] + 1)
    start = starts[0]
    for end in range(start + 1, len(lines)):
        if lines[end].strip() == LAYOUT_END:
            return start, end
        if not lines[end].startswith("#"):
            break
    raise GuiScriptError("The layout block is not closed", start + 1)


def _find_region(lines):
    starts = [index for index, line in enumerate(lines) if line.strip().startswith(_BEGIN_PREFIX)]
    ends = [index for index, line in enumerate(lines) if line.strip() == END]
    if len(starts) != 1 or len(ends) != 1 or ends[0] < starts[0]:
        line = (starts[1:] or ends[1:] or starts or ends or [None])[0]
        raise GuiScriptError("The generated block markers are missing or duplicated",
                             None if line is None else line + 1)
    indent = lines[starts[0]][:len(lines[starts[0]]) - len(lines[starts[0]].lstrip())]
    return starts[0], ends[0], indent


def parse(source):
    """Return {layout, warnings} for a builder script."""
    lines = source.splitlines()
    start, end = _find_layout(lines)
    try:
        data = json.loads("\n".join(line[2:] if line.startswith("# ") else line[1:] for line in lines[start + 1:end]))
    except json.JSONDecodeError as error:
        raise GuiScriptError(f"The layout block is damaged: {error.msg}", start + 2 + error.lineno - 1) from None
    if not isinstance(data, dict):
        raise GuiScriptError("The layout block is damaged", start + 1)
    checksum = data.pop("checksum", None)
    layout = normalize(data)
    warnings = []
    try:
        region_start, region_end, _indent_text = _find_region(lines)
    except GuiScriptError as error:
        warnings.append(error.args[0])
    else:
        if checksum is not None and checksum != _checksum(lines[region_start + 1:region_end]):
            warnings.append("The generated block was edited by hand; the builder will replace these edits")
    return {"layout": layout, "warnings": warnings}


# Token-based renames

def _rename(source, class_rename=None, attributes=None, callbacks=None, class_range=None):
    """Rename the class name, `self.<attribute>` references and callback definitions."""
    attributes = attributes or {}
    callbacks = callbacks or {}
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, SyntaxError) as error:
        raise GuiScriptError(f"The script cannot be read: {error}") from None
    significant = [token for token in tokens if token.type not in (
        tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT)]
    edits = []
    for index, token in enumerate(significant):
        if token.type != tokenize.NAME:
            continue
        name = token.string
        previous = significant[index - 1] if index else None
        before = significant[index - 2] if index > 1 else None
        replacement = None
        if class_rename and name == class_rename[0] and not (previous and previous.string == "."):
            replacement = class_rename[1]
        elif previous and previous.string == "." and before and before.string == "self":
            replacement = _renamed_attribute(name, attributes) or callbacks.get(name)
        elif previous and previous.string == "def" and name in callbacks and class_range and \
                class_range[0] <= token.start[0] <= class_range[1]:
            replacement = callbacks[name]
        if replacement and replacement != name:
            edits.append((token.start, token.end, replacement))
    if not edits:
        return source
    lines = source.splitlines(keepends=True)
    for (row, column), (_end_row, end_column), text in sorted(edits, reverse=True):
        line = lines[row - 1]
        lines[row - 1] = line[:column] + text + line[end_column:]
    return "".join(lines)


def _renamed_attribute(name, attributes):
    if name in attributes:
        return attributes[name]
    for old, new in attributes.items():
        if name.startswith(old + "_"):
            suffix = name[len(old) + 1:]
            if suffix in _DERIVED or re.fullmatch(r"page\d+", suffix):
                return f"{new}_{suffix}"
    return None


def _class_node(tree, name):
    return next((node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name), None)


def _syntax_tree(source, purpose):
    try:
        return ast.parse(source)
    except SyntaxError as error:
        raise GuiScriptError(f"The script has a syntax error ({error.msg}); fix it {purpose}", error.lineno) from None


def generate(layout, source=None, renames=None):
    """Create or update a builder script.

    `renames` may hold {"widgets": {old: new}, "callbacks": {old: new}} for
    renames made in the builder since the last generation. Returns
    {source, orphaned, warnings, layout}.
    """
    layout = normalize(layout)
    renames = renames or {}
    if not isinstance(renames, dict):
        raise GuiScriptError("Renames must be an object")
    widget_renames = {str(old): str(new) for old, new in (renames.get("widgets") or {}).items() if old != new}
    callback_renames = {str(old): str(new) for old, new in (renames.get("callbacks") or {}).items() if old != new}
    if source is None or not source.strip():
        text = _template(layout)
        compile(text, "<gui>", "exec", dont_inherit=True)
        return {"source": text, "orphaned": [], "warnings": [], "layout": layout}

    previous = parse(source)
    warnings = list(previous["warnings"])
    old_layout = previous["layout"]
    old_class = old_layout["class"]
    tree = _syntax_tree(source, "before changing the layout")
    node = _class_node(tree, old_class)
    if node is None:
        raise GuiScriptError(f"The script no longer defines the class {old_class}")
    class_rename = None
    if layout["class"] != old_class:
        if _class_node(tree, layout["class"]) is not None:
            raise GuiScriptError(f"The script already defines a class named {layout['class']}")
        class_rename = (old_class, layout["class"])
    existing = {item.name for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))}
    callback_renames = {old: new for old, new in callback_renames.items() if old in existing and new not in existing}

    # Replace the generated block and the layout data first; the renames below then fix user code.
    lines = source.splitlines()
    region_start, region_end, indent = _find_region(lines)
    region = _indent(_region_lines(layout), indent)
    layout_start, layout_end = _find_layout(lines)
    if not region_start < region_end < layout_start:
        raise GuiScriptError("The layout block must follow the generated block", layout_start + 1)
    layout_text = _layout_lines(layout, _checksum(region))
    new_lines = (lines[:region_start + 1] + region + lines[region_end:layout_start] + layout_text
                 + lines[layout_end + 1:])
    text = "\n".join(new_lines) + "\n"
    shift = len(region) - (region_end - region_start - 1)
    class_range = (node.lineno, node.end_lineno + shift)
    text = _rename(text, class_rename, widget_renames, callback_renames, class_range)

    tree = _syntax_tree(text, "before changing the layout")
    node = _class_node(tree, layout["class"])
    existing = {item.name for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))}
    needed = _callbacks(layout)
    missing = [(callback, kinds) for callback, kinds in needed.items() if callback not in existing]
    if missing:
        lines = text.splitlines()
        stubs = []
        for callback, kinds in missing:
            stubs.append("")
            stubs += _indent(_stub_lines(callback, kinds, layout), indent)
        insert_at = node.end_lineno
        lines[insert_at:insert_at] = stubs
        text = "\n".join(lines) + "\n"
    old_callbacks = {callback_renames.get(name, name) for name in _callbacks(old_layout)}
    orphaned = sorted(name for name in old_callbacks if name not in needed and name in existing)
    try:
        compile(text, "<gui>", "exec", dont_inherit=True)
    except SyntaxError as error:
        raise GuiScriptError(f"The updated script would not compile ({error.msg})", error.lineno) from None
    return {"source": text, "orphaned": orphaned, "warnings": warnings, "layout": layout}
