"""Build the single-file HTML deck of the in-class talk: agentfail-talk-ko.html.

Sources, all in src/ next to this script:
- deck/deck.css and deck/slides/<id>.html: the Korean slides.
- demo.html: the demo slide; demo_6504.json: the run it replays (written by dump_demo.py).
- base.css (the defaults the slides were designed against), shell.css and shell.js (presenter shell, demo replay).

The fonts are subset to the characters the deck uses and embedded, so the file needs no network. Put these
files (Google Fonts, SIL Open Font License 1.1) in one folder and pass it with --fonts:
NotoSansKR-VF.ttf, Sora-VF.ttf, DMMono-Regular.ttf, DMMono-Medium.ttf.

usage: python presentation/build.py [--fonts DIR] [--out FILE]
"""
import argparse
import base64
import io
import json
import re
from pathlib import Path

from fontTools import subset as ftsubset
from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
ORDER = ["cover", "problem", "pipeline", "scaling", "predictability", "monitor", "demo", "takeaways"]
FACES = [  # family, file, weight (a range for variable fonts)
    ("Noto Sans KR", "NotoSansKR-VF.ttf", "100 900"),
    ("Sora", "Sora-VF.ttf", "100 800"),
    ("DM Mono", "DMMono-Regular.ttf", "400"),
    ("DM Mono", "DMMono-Medium.ttf", "500"),
]
EXTRA_CHARS = " ⁠…·–—−←→×²"
PROG = re.compile(r'<div class="prog">(?:<div class="pc[^"]*"></div>)*</div>')
HINT = ('<div id="hint" aria-hidden="true"><b>→</b> <b>Space</b> 다음 · <b>←</b> 이전 · '
        '<b>F</b> 전체 화면 · 시연 슬라이드에서 <b>Space</b>로 재생</div>')


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def prog(k: int, n: int) -> str:
    cells = "".join('<div class="pc{}"></div>'.format(" done" if i < k else " now" if i == k else "")
                    for i in range(n))
    return '<div class="prog">' + cells + "</div>"


def sections() -> str:
    out = []
    for k, name in enumerate(ORDER):
        src = SRC / "demo.html" if name == "demo" else SRC / "deck" / "slides" / f"{name}.html"
        html, n = PROG.subn(prog(k, len(ORDER)), read(src).strip(), count=1)
        if n != 1:
            raise SystemExit(f"no progress strip in {src}")
        out.append(html.replace("<a href=", '<a target="_blank" rel="noopener" href='))
    return "\n".join(out)


def demo_json() -> str:
    d = json.loads(read(SRC / "demo_6504.json"))
    keep = ("run_id", "dataset", "framework", "model", "instance_id", "resolved", "chars_per_token", "target_fpr",
            "scores", "thresholds", "summary")
    data = {k: d[k] for k in keep}
    data["steps"] = [{k: s[k] for k in ("i", "type", "cmd", "err", "tf", "tp", "cum_chars")} for s in d["steps"]]
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def subset_font(path: Path, text: str) -> bytes:
    opts = ftsubset.Options()
    opts.flavor = "woff"
    opts.layout_features = ["*"]
    opts.hinting = False
    opts.notdef_outline = True
    opts.name_IDs = ["*"]
    opts.name_languages = ["*"]
    font = TTFont(str(path), recalcTimestamp=False)  # keep the font's own date, so rebuilds are byte-identical
    sub = ftsubset.Subsetter(options=opts)
    sub.populate(text=text)
    sub.subset(font)
    buf = io.BytesIO()
    ftsubset.save_font(font, buf, opts)
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fonts", type=Path, default=HERE / "fonts", help="folder with the four font files")
    ap.add_argument("--out", type=Path, default=HERE / "agentfail-talk-ko.html")
    args = ap.parse_args()
    missing = [file for _, file, _ in FACES if not (args.fonts / file).is_file()]
    if missing:
        raise SystemExit(f"missing in {args.fonts}: {', '.join(missing)} (Google Fonts; see this script's docstring)")

    css = read(SRC / "base.css") + "\n" + read(SRC / "deck" / "deck.css") + "\n" + read(SRC / "shell.css")
    page = (
        '<!doctype html>\n<html lang="ko">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>에이전트의 실패는 언제 예측 가능해지는가? · 발표</title>\n"
        "<!-- Fonts: Noto Sans KR, Sora, DM Mono (SIL Open Font License 1.1), subset and embedded. -->\n"
        "<style>\n/*FONTS*/\n</style>\n<style>\n" + css + "</style>\n</head>\n<body>\n"
        '<div id="viewport"><div id="stage">\n' + sections() + "\n</div></div>\n"
        '<div id="hud" aria-hidden="true"><span id="hud-n"></span></div>\n' + HINT + "\n"
        '<script type="application/json" id="demo-data">' + demo_json() + "</script>\n"
        "<script>\n" + read(SRC / "shell.js") + "</script>\n</body>\n</html>\n"
    )
    text = "".join(sorted(set(page) | set(EXTRA_CHARS) | {chr(c) for c in range(0x20, 0x7F)}))
    faces = []
    for family, file, weight in FACES:
        data = subset_font(args.fonts / file, text)
        print(f"{file}: {len(data) / 1024:.0f} KB")
        b64 = base64.b64encode(data).decode("ascii")
        faces.append(f"@font-face {{ font-family: '{family}'; src: url(data:font/woff;base64,{b64}) format('woff'); "
                     f"font-weight: {weight}; font-style: normal; font-display: block; }}")
    page = page.replace("/*FONTS*/", "\n".join(faces), 1)
    args.out.write_text(page, encoding="utf-8", newline="\n")
    print(f"{args.out}: {len(page.encode('utf-8')) / 1024:.0f} KB, {len(ORDER)} slides, {len(text)} characters kept")


if __name__ == "__main__":
    main()
