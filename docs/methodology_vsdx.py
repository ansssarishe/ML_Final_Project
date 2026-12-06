# exports the methodological figure as an editable Visio file (every box, text, bar and arrow is its own shape)
# usage: python docs/methodology_vsdx.py   ->  docs/methodology.vsdx
# it draws the figure with docs/methodology.py and converts the matplotlib objects to Visio shapes 1:1
import runpy
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib.colors as mcolors
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
NS = 'xmlns="http://schemas.microsoft.com/office/visio/2012/main" ' \
     'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
UNIT = 10.0                                   # figure units per inch (canvas is 150 x 96 units = 15 x 9.6 in)


def hexcolor(c):
    r, g, b, a = mcolors.to_rgba(c)
    return "#{:02X}{:02X}{:02X}".format(int(r * 255), int(g * 255), int(b * 255)), a


def cell(n, v, u=None):
    return f'<Cell N="{n}" V="{v}"' + (f' U="{u}"' if u else "") + "/>"


class Shapes:
    def __init__(self):
        self.items, self.next_id = [], 1

    def add(self, x, y, w, h, geometry, fill=None, line=None, dashed=False, lw_pt=1.0, rounding=0.0,
            text=None, end_arrow=False, extra=""):
        # x, y = bottom-left in inches; geometry = list of rows in local inches
        sid = self.next_id
        self.next_id += 1
        w, h = max(w, 0.001), max(h, 0.001)
        cells = [cell("PinX", x + w / 2), cell("PinY", y + h / 2), cell("Width", w), cell("Height", h),
                 cell("LocPinX", w / 2), cell("LocPinY", h / 2), cell("Angle", 0)]
        if fill:
            col, alpha = fill
            cells += [cell("FillForegnd", col), cell("FillPattern", 1), cell("FillForegndTrans", round(1 - alpha, 3)),
                      cell("FillBkgnd", col), cell("ShdwPattern", 0)]
        else:
            cells += [cell("FillPattern", 0)]
        if line:
            cells += [cell("LineColor", line), cell("LinePattern", 2 if dashed else 1),
                      cell("LineWeight", lw_pt / 72, "PT"), cell("Rounding", rounding)]
        else:
            cells += [cell("LinePattern", 0)]
        if end_arrow:
            cells += [cell("EndArrow", 13), cell("EndArrowSize", 1)]
        body = "".join(cells) + extra
        geo = ""
        if geometry:
            closed = geometry[0][0] != "open"
            rows = geometry[1:] if geometry[0][0] in ("open", "closed") else geometry
            g = [cell("NoFill", 0 if (fill and closed) else 1), cell("NoLine", 0 if line else 1), cell("NoShow", 0)]
            for i, (kind, *vals) in enumerate(rows, 1):
                if kind == "Ellipse":
                    cx, cy, rx, ry = vals
                    g.append(f'<Row T="Ellipse" IX="{i}">{cell("X", cx)}{cell("Y", cy)}{cell("A", cx + rx)}'
                             f'{cell("B", cy)}{cell("C", cx)}{cell("D", cy + ry)}</Row>')
                else:
                    g.append(f'<Row T="{kind}" IX="{i}">{cell("X", vals[0])}{cell("Y", vals[1])}</Row>')
            geo = '<Section N="Geometry" IX="0">' + "".join(g) + "</Section>"
        txt = text or ""
        self.items.append(f'<Shape ID="{sid}" Type="Shape" LineStyle="0" FillStyle="0" TextStyle="0">'
                          f'{body}{geo}{txt}</Shape>')

    def rect_geometry(self, w, h):
        return [("closed",), ("MoveTo", 0, 0), ("LineTo", w, 0), ("LineTo", w, h), ("LineTo", 0, h),
                ("LineTo", 0, 0)]


def text_block(t, s):
    # one matplotlib Text -> a borderless Visio text shape with the same anchor, size, weight and colour
    raw = t.get_text()
    if not raw.strip():
        return
    x, y = (v / UNIT for v in t.get_position())
    size = t.get_fontsize()
    rows = raw.split("\n")
    spacing = getattr(t, "_linespacing", 1.2)
    spacing = spacing if isinstance(spacing, (int, float)) else 1.2
    w = max(len(r) for r in rows) * size * 0.58 / 72 * 1.12 + 0.08
    h = len(rows) * size * spacing / 72 + 0.04
    ha, va = t.get_ha(), t.get_va()
    left = x if ha == "left" else x - w / 2 if ha == "center" else x - w
    if va == "top":
        bottom = y - h
    elif va in ("bottom", "baseline"):
        bottom = y
    else:
        bottom = y - h / 2
    col, _ = hexcolor(t.get_color())
    bold = 1 if t.get_fontweight() in ("bold", "heavy", 700, "semibold") else 0
    halign = {"left": 0, "center": 1, "right": 2}[ha]
    valign = {"top": 0, "center": 1, "center_baseline": 1}.get(va, 2)
    extra = (cell("LeftMargin", 0) + cell("RightMargin", 0) + cell("TopMargin", 0) + cell("BottomMargin", 0)
             + cell("VerticalAlign", valign)
             + f'<Section N="Character"><Row IX="0">{cell("Font", "Calibri")}{cell("Color", col)}'
               f'{cell("Style", bold)}{cell("Size", round(size / 72, 5), "PT")}</Row></Section>'
             + f'<Section N="Paragraph"><Row IX="0">{cell("HorzAlign", halign)}'
               f'{cell("SpLine", -spacing, None)}</Row></Section>')
    s.add(left, bottom, w, h, None, text=f"<Text>{escape(raw)}</Text>", extra=extra)


def build():
    ns = runpy.run_path(str(HERE / "methodology.py"), run_name="__vsdx__")
    ax = ns["ax"]
    s = Shapes()
    patches = sorted(enumerate(ax.patches), key=lambda p: (p[1].get_zorder(), p[0]))
    later = []
    for _, p in patches:
        if isinstance(p, FancyArrowPatch):
            later.append(p)
            continue
        ec = p.get_edgecolor()
        line = None if ec[3] == 0 or p.get_linewidth() == 0 else hexcolor(ec)[0]
        fc = p.get_facecolor()
        fill = None if fc[3] == 0 else hexcolor(fc)
        dashed = p.get_linestyle() in ("--", "dashed")
        if isinstance(p, Circle):
            (cx, cy), r = (v / UNIT for v in p.center), p.radius / UNIT
            s.add(cx - r, cy - r, 2 * r, 2 * r, [("closed",), ("Ellipse", r, r, r, r)], fill=fill, line=line)
            continue
        x, y = p.get_x() / UNIT, p.get_y() / UNIT
        w, h = p.get_width() / UNIT, p.get_height() / UNIT
        rounding = 0.12 if isinstance(p, FancyBboxPatch) else 0.0
        s.add(x, y, w, h, s.rect_geometry(w, h), fill=fill, line=line, dashed=dashed,
              lw_pt=p.get_linewidth(), rounding=rounding)
    # filled areas (the error distribution zones)
    for coll in ax.collections:
        if not isinstance(coll, PolyCollection):
            continue
        fc = coll.get_facecolor()[0]
        alpha = coll.get_alpha() if coll.get_alpha() is not None else fc[3]
        for path in coll.get_paths():
            v = path.vertices / UNIT
            x0, y0 = v.min(axis=0)
            w, h = v.max(axis=0) - (x0, y0)
            rows = [("closed",), ("MoveTo", *(v[0] - (x0, y0)))] + [("LineTo", *(pt - (x0, y0))) for pt in v[1:]]
            s.add(x0, y0, w, h, rows, fill=(hexcolor(fc)[0], alpha))
    # plain lines (curve outline, axis)
    for ln in ax.lines:
        v = np.column_stack([ln.get_xdata(), ln.get_ydata()]) / UNIT
        x0, y0 = v.min(axis=0)
        w, h = v.max(axis=0) - (x0, y0)
        rows = [("open",), ("MoveTo", *(v[0] - (x0, y0)))] + [("LineTo", *(pt - (x0, y0))) for pt in v[1:]]
        s.add(x0, y0, w, h, rows, line=hexcolor(ln.get_color())[0], lw_pt=ln.get_linewidth())
    # arrows
    for p in later:
        (ax_, ay), (bx, by) = (np.array(q) / UNIT for q in p._posA_posB)
        x0, y0 = min(ax_, bx), min(ay, by)
        w, h = abs(bx - ax_), abs(by - ay)
        rows = [("open",), ("MoveTo", ax_ - x0, ay - y0), ("LineTo", bx - x0, by - y0)]
        col = hexcolor(p.get_edgecolor())[0]
        s.add(x0, y0, w, h, rows, line=col, dashed=p.get_linestyle() in ("--", "dashed"),
              lw_pt=p.get_linewidth(), end_arrow=True)
    for t in ax.texts:
        text_block(t, s)
    return s


def write(shapes, out):
    page_w, page_h = 15.0, 9.6
    files = {
        "[Content_Types].xml":
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/visio/document.xml" ContentType="application/vnd.ms-visio.drawing.main+xml"/>'
            '<Override PartName="/visio/pages/pages.xml" ContentType="application/vnd.ms-visio.pages+xml"/>'
            '<Override PartName="/visio/pages/page1.xml" ContentType="application/vnd.ms-visio.page+xml"/>'
            '<Override PartName="/visio/windows.xml" ContentType="application/vnd.ms-visio.windows+xml"/>'
            '<Override PartName="/docProps/core.xml" '
            'ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
            '<Override PartName="/docProps/app.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
            '</Types>',
        "_rels/.rels":
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.microsoft.com/visio/2010/relationships/document" '
            'Target="visio/document.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/'
            'core-properties" Target="docProps/core.xml"/>'
            '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
            'extended-properties" Target="docProps/app.xml"/>'
            '</Relationships>',
        "docProps/core.xml":
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>RentScope Almaty methodology</dc:title>'
            '</cp:coreProperties>',
        "docProps/app.xml":
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
            '<Application>Microsoft Visio</Application></Properties>',
        "visio/_rels/document.xml.rels":
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.microsoft.com/visio/2010/relationships/pages" '
            'Target="pages/pages.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.microsoft.com/visio/2010/relationships/windows" '
            'Target="windows.xml"/>'
            '</Relationships>',
        "visio/document.xml":
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><VisioDocument {NS} xml:space="preserve">'
            '<DocumentSettings TopPage="0" DefaultTextStyle="0" DefaultLineStyle="0" DefaultFillStyle="0" '
            'DefaultGuideStyle="0"><GlueSettings>9</GlueSettings><SnapSettings>65847</SnapSettings>'
            '<SnapExtensions>34</SnapExtensions><DynamicGridEnabled>0</DynamicGridEnabled></DocumentSettings>'
            '<Colors><ColorEntry IX="0" RGB="#000000"/><ColorEntry IX="1" RGB="#FFFFFF"/></Colors>'
            '<FaceNames><FaceName NameU="Calibri" UnicodeRanges="-536859905 -1073732485 9 0" '
            'CharSets="536871423 0" Panos="2 15 5 2 2 2 4 3 2 4" Flags="325"/></FaceNames>'
            '<StyleSheets><StyleSheet ID="0" NameU="No Style" IsCustomNameU="1" Name="No Style" IsCustomName="1">'
            + cell("EnableLineProps", 1) + cell("EnableFillProps", 1) + cell("EnableTextProps", 1)
            + cell("HideForApply", 0) + cell("LineWeight", 0.01041666666666667) + cell("LineColor", 0)
            + cell("LinePattern", 1) + cell("Rounding", 0) + cell("EndArrowSize", 2) + cell("BeginArrow", 0)
            + cell("EndArrow", 0) + cell("LineCap", 0) + cell("BeginArrowSize", 2) + cell("LineColorTrans", 0)
            + cell("FillForegnd", 1) + cell("FillBkgnd", 0) + cell("FillPattern", 1) + cell("ShdwForegnd", 0)
            + cell("ShdwPattern", 0) + cell("FillForegndTrans", 0) + cell("FillBkgndTrans", 0)
            + cell("LeftMargin", 0.05555555555555555) + cell("RightMargin", 0.05555555555555555)
            + cell("TopMargin", 0.05555555555555555) + cell("BottomMargin", 0.05555555555555555)
            + cell("VerticalAlign", 1) + cell("TextBkgnd", 0)
            + '<Section N="Character"><Row IX="0">' + cell("Font", "Calibri") + cell("Color", 0)
            + cell("Style", 0) + cell("Size", 0.1666666666666667) + '</Row></Section>'
            + '<Section N="Paragraph"><Row IX="0">' + cell("SpLine", -1.2) + cell("HorzAlign", 1)
            + '</Row></Section></StyleSheet></StyleSheets></VisioDocument>',
        "visio/windows.xml":
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Windows ClientWidth="1600" '
            f'ClientHeight="900" {NS} xml:space="preserve"><Window ID="0" WindowType="Drawing" WindowState="1073741824" '
            'WindowLeft="0" WindowTop="0" WindowWidth="1600" WindowHeight="900" ContainerType="Page" Page="0" '
            'ViewScale="-1" ViewCenterX="7.5" ViewCenterY="4.8"><ShowRulers>1</ShowRulers><ShowGrid>0</ShowGrid>'
            '<ShowPageBreaks>0</ShowPageBreaks><ShowGuides>1</ShowGuides><ShowConnectionPoints>1</ShowConnectionPoints>'
            '<GlueSettings>9</GlueSettings><SnapSettings>65847</SnapSettings><SnapExtensions>34</SnapExtensions>'
            '<DynamicGridEnabled>0</DynamicGridEnabled><TabSplitterPos>0.5</TabSplitterPos></Window></Windows>',
        "visio/pages/_rels/pages.xml.rels":
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.microsoft.com/visio/2010/relationships/page" '
            'Target="page1.xml"/></Relationships>',
        "visio/pages/pages.xml":
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Pages {NS} xml:space="preserve">'
            '<Page ID="0" NameU="Methodology" Name="Methodology" ViewScale="-1" ViewCenterX="7.5" ViewCenterY="4.8">'
            '<PageSheet LineStyle="0" FillStyle="0" TextStyle="0">'
            + cell("PageWidth", page_w) + cell("PageHeight", page_h) + cell("ShdwOffsetX", 0.125)
            + cell("ShdwOffsetY", -0.125) + cell("PageScale", 1, "IN") + cell("DrawingScale", 1, "IN")
            + cell("DrawingSizeType", 0) + cell("DrawingScaleType", 0) + cell("InhibitSnap", 0)
            + cell("PageLockReplace", 0, "BOOL") + cell("PageLockDuplicate", 0, "BOOL") + cell("UIVisibility", 0)
            + cell("ShdwType", 0) + cell("ShdwObliqueAngle", 0) + cell("ShdwScaleFactor", 1)
            + cell("DrawingResizeType", 1) + cell("PageShapeSplit", 1) + cell("PrintPageOrientation", 2)
            + '</PageSheet><Rel r:id="rId1"/></Page></Pages>',
        "visio/pages/page1.xml":
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><PageContents {NS} xml:space="preserve">'
            '<Shapes>' + "".join(shapes.items) + '</Shapes></PageContents>',
    }
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ["[Content_Types].xml", "_rels/.rels", "docProps/core.xml", "docProps/app.xml",
                     "visio/document.xml", "visio/_rels/document.xml.rels", "visio/windows.xml",
                     "visio/pages/pages.xml", "visio/pages/_rels/pages.xml.rels", "visio/pages/page1.xml"]:
            z.writestr(name, files[name])


if __name__ == "__main__":
    shapes = build()
    out = HERE / "methodology.vsdx"
    write(shapes, out)
    print(f"saved {out.relative_to(HERE.parent)} ({len(shapes.items)} shapes)")
