"""Dessine la mascotte des diapositives (un petit squelette) : python report/mascotte.py"""
from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

OUT = Path(__file__).resolve().parent / "img" / "mascotte"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
INK, BONE, HOT = "#10212B", "#FFFFFF", "#FF7A59"


def bone(pts, w=17):
    """Os : trait blanc bordé de noir, avec une boule à chaque articulation."""
    p = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
    balls = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{w * .72:.1f}" fill="{{}}"{{}}/>' for x, y in pts)
    st = 'fill="none" stroke-linecap="round" stroke-linejoin="round"'
    return (f'<path d="{p}" {st} stroke="{INK}" stroke-width="{w + 10}"/>'
            + balls.format(*[q for _ in pts for q in (INK, f' stroke="{INK}" stroke-width="10"')])
            + f'<path d="{p}" {st} stroke="{BONE}" stroke-width="{w}"/>'
            + balls.format(*[q for _ in pts for q in (BONE, "")]))


def arm(side, a1, a2):
    """Bras depuis l'épaule ; angles en degrés, 0 = vers le bas, positif = vers l'extérieur."""
    x, y = 200 + side * 78, 262
    pts = [(x, y)]
    for a, n in ((a1, 82), (a2, 78)):
        x, y = x + side * n * math.sin(math.radians(a)), y + n * math.cos(math.radians(a))
        pts.append((x, y))
    hand = []
    for k in (-38, 0, 38):
        q = math.radians(a2 + k)
        hand.append(bone([(x, y), (x + side * 27 * math.sin(q), y + 27 * math.cos(q))], 9))
    return "".join(hand) + bone(pts)


EYES = {
    "open": '<ellipse cx="163" cy="118" rx="23" ry="27" fill="{i}"/><ellipse cx="237" cy="118" rx="23" ry="27" fill="{i}"/>'
            '<circle cx="{l}" cy="{t}" r="8" fill="#fff"/><circle cx="{r}" cy="{t}" r="8" fill="#fff"/>',
    "happy": '<path d="M140 126 Q163 88 186 126" class="s"/><path d="M214 126 Q237 88 260 126" class="s"/>',
}
MOUTH = {
    "smile": '<path d="M160 166 Q200 200 240 166" class="s"/><path d="M180 171v14M200 176v14M220 171v14" class="t"/>',
    "flat": '<path d="M168 178 H232" class="s"/><path d="M184 171v14M200 171v14M216 171v14" class="t"/>',
    "sad": '<path d="M166 188 Q200 160 234 188" class="s"/>',
    "oh": '<ellipse cx="200" cy="178" rx="13" ry="15" fill="{i}"/>',
}


def svg(left, right, eyes="open", look=(6, -8), mouth="smile", brow="", tilt=0):
    e = EYES[eyes].format(i=INK, l=163 + look[0], r=237 + look[0], t=118 + look[1])
    ribs = ""
    for k, w in enumerate((74, 80, 74, 60)):
        y = 270 + k * 31
        ribs += "".join(bone([(200, y), (200 + s * w * .62, y - 7), (200 + s * w, y + 15)], 10) for s in (-1, 1))
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="-80 0 570 520" width="1140" height="1040">
<style>.s{{fill:none;stroke:{INK};stroke-width:9;stroke-linecap:round}}.t{{fill:none;stroke:{INK};stroke-width:5;stroke-linecap:round}}</style>
{bone([(200, 215), (200, 440)], 20)}{ribs}
{bone([(132, 258), (200, 246), (268, 258)], 13)}
<path d="M200 418 C150 400 118 424 128 462 C140 498 180 488 200 468 C220 488 260 498 272 462 C282 424 250 400 200 418Z" fill="{BONE}" stroke="{INK}" stroke-width="6"/>
{arm(-1, *left)}{arm(1, *right)}
<path d="M150 236 C146 300 168 330 200 334 C232 330 254 300 250 236 M200 334 V372" fill="none" stroke="{INK}" stroke-width="15" stroke-linecap="round"/>
<path d="M150 236 C146 300 168 330 200 334 C232 330 254 300 250 236 M200 334 V372" fill="none" stroke="{HOT}" stroke-width="8" stroke-linecap="round"/>
<circle cx="200" cy="384" r="17" fill="#FFC94A" stroke="{INK}" stroke-width="6"/>
<g transform="rotate({tilt} 200 200)">
<path d="M200 22 C120 22 92 74 96 122 C98 150 112 160 132 166 L136 198 Q138 214 156 214 H244 Q262 214 264 198 L268 166 C288 160 302 150 304 122 C308 74 280 22 200 22Z" fill="{BONE}" stroke="{INK}" stroke-width="7"/>
{e}<path d="M200 138 l-9 15 h18z" fill="{INK}"/>{MOUTH[mouth].format(i=INK)}{brow}</g></svg>"""


BROW = '<path d="M140 84 L182 76 M218 66 L260 82" class="s"/>'
WORRY = '<path d="M138 88 L176 72 M224 72 L262 88" class="s"/>'
POSES = {
    "salut": svg((25, -10), (130, 165), "happy", tilt=-4),
    "pense": svg((20, -35), (35, 205), look=(7, -11), mouth="flat", brow=BROW, tilt=5),
    "content": svg((140, 170), (140, 170), "happy"),
    "bof": svg((40, 115), (40, 115), look=(0, -10), mouth="flat", brow=BROW, tilt=-6),
    "montre": svg((20, -30), (95, 90), look=(9, 0)),
    "triste": svg((14, 4), (14, 4), look=(0, 9), mouth="sad", brow=WORRY, tilt=6),
    "stop": svg((20, -35), (85, 178), look=(0, 0), mouth="oh", brow=WORRY),
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        t = Path(t)
        page = "".join(f'<div style="position:absolute;left:{i * 1160}px;top:0">{q}</div>' for i, q in enumerate(POSES.values()))
        (t / "p.html").write_text(f'<body style="margin:0">{page}', encoding="utf-8")
        subprocess.run([EDGE, "--headless=new", f"--user-data-dir={t / 'prof'}", "--no-first-run", "--hide-scrollbars",
                        "--default-background-color=00000000", f"--window-size={1160 * len(POSES)},1040",
                        f"--screenshot={t / 'p.png'}", (t / "p.html").as_uri()],
                       check=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=60)
        im = Image.open(t / "p.png").convert("RGBA")
        for i, k in enumerate(POSES):
            q = im.crop((i * 1160, 0, i * 1160 + 1140, 1040))
            q.crop(q.getbbox()).save(OUT / f"{k}.png")
