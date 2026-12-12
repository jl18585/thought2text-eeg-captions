"""Turn the scatter chart into a native dot-and-whisker plot.
pptxgenjs writes the dot series; this adds one two-point line series per group for the 95% CI
(lower..upper bound, straight from Table II) and a dashed chance line. All values are also written
into the chart's embedded workbook, so 'Edit Data' in PowerPoint shows and drives them."""
import sys, zipfile, io, re
src, dst = sys.argv[1], sys.argv[2]
ORDER = sys.argv[3] if len(sys.argv) > 3 else "dots_first"
GROUPS = "ABCDE"
EST   = [50.5, 49.0, 51.1, 48.1, 50.4]
LOWER = [46.7, 45.3, 47.3, 44.5, 46.8]
UPPER = [54.2, 52.6, 55.0, 51.8, 54.0]
ROW   = [5, 4, 3, 2, 1]
CH_X, CH_Y = [50, 50], [0.5, 5.5]

def ref(f, vals):
    pts = "".join(f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>' for i, v in enumerate(vals))
    return f'<c:numRef><c:f>{f}</c:f><c:numCache><c:formatCode>General</c:formatCode><c:ptCount val="{len(vals)}"/>{pts}</c:numCache></c:numRef>'
def line_ser(i, name_ref, name, xf, xs, yf, ys, clr, w, dash):
    return (f'<c:ser><c:idx val="{i}"/><c:order val="{i}"/>'
            f'<c:tx><c:strRef><c:f>{name_ref}</c:f><c:strCache><c:ptCount val="1"/><c:pt idx="0"><c:v>{name}</c:v></c:pt></c:strCache></c:strRef></c:tx>'
            f'<c:spPr><a:ln w="{w}" cap="flat"><a:solidFill><a:schemeClr val="{clr}"/></a:solidFill><a:prstDash val="{dash}"/><a:round/></a:ln></c:spPr>'
            '<c:marker><c:symbol val="none"/></c:marker>'
            f'<c:xVal>{ref(xf, xs)}</c:xVal><c:yVal>{ref(yf, ys)}</c:yVal><c:smooth val="0"/></c:ser>')

def patch_chart(x):
    i, j = x.find("<c:ser>"), x.find("</c:ser>") + len("</c:ser>")
    assert x.count("<c:ser>") == 1
    dots = x[i:j]
    def dots_at(n):
        return dots.replace('<c:idx val="0"/>', f'<c:idx val="{n}"/>').replace('<c:order val="0"/>', f'<c:order val="{n}"/>')
    def lines(start):
        out = [line_ser(start, "Sheet1!$H$1", "Chance (50%)", "Sheet1!$G$2:$G$3", CH_X, "Sheet1!$H$2:$H$3", CH_Y, "tx2", 19050, "dash")]
        for k, g in enumerate(GROUPS):
            r = k + 2
            out.append(line_ser(start + 1 + k, f"Sheet1!$I${r}", f"95% CI, group {g}", f"Sheet1!$C${r}:$D${r}", [LOWER[k], UPPER[k]],
                                f"Sheet1!$E${r}:$F${r}", [ROW[k], ROW[k]], "tx1", 22225, "solid"))
        return "".join(out)
    ser = lines(0) + dots_at(6) if ORDER == "dots_last" else dots_at(0) + lines(1)
    return x[:i] + ser + x[j:]

def patch_workbook(blob):
    zin = zipfile.ZipFile(io.BytesIO(blob)); out = io.BytesIO(); zout = zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED)
    s = lambda c, r, t: f'<c r="{c}{r}" t="inlineStr"><is><t>{t}</t></is></c>'
    n = lambda c, r, v: f'<c r="{c}{r}"><v>{v}</v></c>'
    for it in zin.infolist():
        d = zin.read(it.filename)
        if it.filename == "xl/worksheets/sheet1.xml":
            x = d.decode("utf8")
            extra = {1: s("C", 1, "95% CI lower") + s("D", 1, "95% CI upper") + s("E", 1, "Row (CI start)") + s("F", 1, "Row (CI end)")
                        + s("G", 1, "Chance line x") + s("H", 1, "Chance (50%)") + s("I", 1, "CI series name")}
            for k, g in enumerate(GROUPS):
                r = k + 2
                extra[r] = n("C", r, LOWER[k]) + n("D", r, UPPER[k]) + n("E", r, ROW[k]) + n("F", r, ROW[k])
                if k < 2: extra[r] += n("G", r, CH_X[k]) + n("H", r, CH_Y[k])
                extra[r] += s("I", r, f"95% CI, group {g}")
            for r, cells in extra.items():
                pat = re.compile(rf'(<row r="{r}" spans=")1:2(">.*?)(</row>)')
                assert pat.search(x), r
                x = pat.sub(lambda m: m.group(1) + "1:9" + m.group(2) + cells + m.group(3), x, count=1)
            x = x.replace('<dimension ref="A1:B6"/>', '<dimension ref="A1:I6"/>')
            d = x.encode("utf8")
        zout.writestr(it, d)
    zout.close(); return out.getvalue()

zin = zipfile.ZipFile(src); zout = zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED)
chart = [n for n in zin.namelist() if n.startswith("ppt/charts/chart") and b"<c:scatterChart>" in zin.read(n)]
assert len(chart) == 1, chart
rels = zin.read(chart[0].replace("charts/", "charts/_rels/") + ".rels").decode()
wb = "ppt/embeddings/" + re.search(r'embeddings/([^"]+)"', rels).group(1)
for it in zin.infolist():
    d = zin.read(it.filename)
    if it.filename == chart[0]: d = patch_chart(d.decode("utf8")).encode("utf8")
    elif it.filename == wb: d = patch_workbook(d)
    zout.writestr(it, d)
zout.close()
print("patched", chart[0], "and", wb, "->", dst, f"({ORDER})")
