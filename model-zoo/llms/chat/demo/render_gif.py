"""Renders an asciicast v2 recording (demo/record.py) as an animated GIF in a
terminal window.  Needs Pillow; the terminal emulation covers what the chat
bot prints (cursor moves, erase, SGR colors, deferred wrap, wide chars).

    python render_gif.py demo.cast demo.gif

Fonts: DejaVu Sans Mono (regular, bold) and DejaVu Sans from --font-dir
(default: /usr/share/fonts/truetype/dejavu, else demo/fonts); Microsoft
YaHei or Noto Sans CJK for CJK characters if installed.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
# A spinner line of con_status() ("⠙ Reading 12/104 tokens") that replaces
# the previous one: the recording plays these waits faster (--status-speed).
STATUS_LINE = re.compile(r"(\x1b\[\?25l)?\r\x1b\[K  \x1b\[[0-9;]*m[⠀-⣿]")
BACKGROUND = (17, 17, 27)
WINDOW = (30, 30, 46)
TITLE_BAR = (24, 24, 37)
FOREGROUND = (205, 214, 244)
ANSI = [  # Catppuccin Mocha: black, red, green, yellow, blue, magenta, cyan, white
    (69, 71, 90),
    (243, 139, 168),
    (166, 227, 161),
    (249, 226, 175),
    (137, 180, 250),
    (245, 194, 231),
    (148, 226, 213),
    (186, 194, 222),
]
BRIGHT = [
    (88, 91, 112),
    (243, 139, 168),
    (166, 227, 161),
    (249, 226, 175),
    (137, 180, 250),
    (245, 194, 231),
    (148, 226, 213),
    (166, 173, 200),
]
SYSTEM_FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
CJK_FONTS = [
    Path("C:/Windows/Fonts/msyh.ttc"),  # Microsoft YaHei
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
]
CSI = re.compile(r"\x1b\[([?0-9;]*)([A-Za-z~])")
OSC = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
INCOMPLETE = re.compile(r"\x1b(?:\[[?0-9;]*|\][^\x07\x1b]*\x1b?)?\Z")


DEFAULT = (None, False, False)  # cell style: (ANSI color index or None, bold, dim)


def char_width(char: str) -> int:
    if unicodedata.combining(char):
        return 0
    return 2 if unicodedata.east_asian_width(char) in "WF" else 1


class Screen:
    def __init__(self, cols: int, rows: int) -> None:
        self.cols, self.rows = cols, rows
        self.cells = [[(" ", DEFAULT)] * cols for _ in range(rows)]
        self.x = self.y = 0
        self.style = DEFAULT
        self.wrap_pending = False
        self.cursor_visible = True
        self.title = ""
        self.pending = ""

    def snapshot(self) -> tuple:
        return (
            tuple(tuple(row) for row in self.cells),
            self.x,
            self.y,
            self.cursor_visible,
        )

    def _line_feed(self) -> None:
        if self.y == self.rows - 1:
            self.cells = self.cells[1:] + [[(" ", DEFAULT)] * self.cols]
        else:
            self.y += 1

    def _put(self, char: str) -> None:
        width = char_width(char)
        if width == 0:
            return
        if self.wrap_pending or self.x + width > self.cols:
            self.x, self.wrap_pending = 0, False
            self._line_feed()
        self.cells[self.y][self.x] = (char, self.style)
        if width == 2 and self.x + 1 < self.cols:
            self.cells[self.y][self.x + 1] = ("", self.style)
        if self.x + width >= self.cols:
            self.x, self.wrap_pending = self.cols - 1, True
        else:
            self.x += width

    def _erase(self, row: int, start: int, end: int) -> None:
        for col in range(start, end):
            self.cells[row][col] = (" ", DEFAULT)

    def _sgr(self, params: list[int]) -> None:
        fg, bold, dim = self.style
        for p in params or [0]:
            if p == 0:
                fg, bold, dim = DEFAULT
            elif p == 1:
                bold = True
            elif p == 2:
                dim = True
            elif p == 22:
                bold = dim = False
            elif 30 <= p <= 37:
                fg = p - 30
            elif 90 <= p <= 97:
                fg = p - 90 + 8
            elif p == 39:
                fg = None
        self.style = (fg, bold, dim)

    def _csi(self, params: str, final: str) -> None:
        private = params.startswith("?")
        values = (
            [int(v) if v else 0 for v in params.lstrip("?").split(";")]
            if params.lstrip("?")
            else []
        )
        n = values[0] if values and values[0] else 1
        if final == "m":
            self._sgr(values)
            return
        if private:
            if final in "hl" and 25 in values:
                self.cursor_visible = final == "h"
            return
        self.wrap_pending = False
        if final == "A":
            self.y = max(0, self.y - n)
        elif final == "B":
            self.y = min(self.rows - 1, self.y + n)
        elif final == "C":
            self.x = min(self.cols - 1, self.x + n)
        elif final == "D":
            self.x = max(0, self.x - n)
        elif final in "Hf":
            self.y = min(self.rows - 1, (values[0] if values else 1) - 1)
            self.x = min(self.cols - 1, (values[1] if len(values) > 1 else 1) - 1)
        elif final == "K":
            mode = values[0] if values else 0
            start, end = {0: (self.x, self.cols), 1: (0, self.x + 1)}.get(
                mode, (0, self.cols)
            )
            self._erase(self.y, start, end)
        elif final == "J":
            mode = values[0] if values else 0
            if mode == 0:
                self._erase(self.y, self.x, self.cols)
                for row in range(self.y + 1, self.rows):
                    self._erase(row, 0, self.cols)
            elif mode in (2, 3):
                for row in range(self.rows):
                    self._erase(row, 0, self.cols)

    def feed(self, text: str) -> None:
        text, self.pending = self.pending + text, ""
        pos = 0
        while pos < len(text):
            char = text[pos]
            if char == "\x1b":
                if INCOMPLETE.match(text, pos):  # the rest comes with the next output
                    self.pending = text[pos:]
                    return
                osc = OSC.match(text, pos)
                if osc:
                    body = osc.group(0)[2:].rstrip("\x07").removesuffix("\x1b\\")
                    if body.startswith(("0;", "2;")):
                        self.title = body[2:]
                    pos = osc.end()
                    continue
                csi = CSI.match(text, pos)
                if csi:
                    self._csi(csi.group(1), csi.group(2))
                    pos = csi.end()
                    continue
                pos += 1
                continue
            if char == "\r":
                self.x, self.wrap_pending = 0, False
            elif char == "\n":
                self.wrap_pending = False
                self._line_feed()
            elif char == "\b":
                self.x, self.wrap_pending = max(0, self.x - 1), False
            elif char == "\t":
                self.x = min(self.cols - 1, (self.x // 8 + 1) * 8)
            elif char >= " ":
                self._put(char)
            pos += 1


class Renderer:
    PAD, BAR = 16, 34

    def __init__(self, cols: int, rows: int, size: int, font_dir: Path) -> None:
        self.font = ImageFont.truetype(str(font_dir / "DejaVuSansMono.ttf"), size)
        self.bold = ImageFont.truetype(str(font_dir / "DejaVuSansMono-Bold.ttf"), size)
        # For characters the monospace font lacks (braille spinner, CJK, ...).
        self.fallbacks = [
            ImageFont.truetype(str(path), size)
            for path in [font_dir / "DejaVuSans.ttf", *CJK_FONTS]
            if path.exists()
        ]
        self.glyphs: dict[tuple[int, str], bool] = {}
        self.cw = round(self.font.getlength("M"))
        self.ch = round(size * 1.3)
        self.cols, self.rows = cols, rows
        self.row_cache: dict[tuple, Image.Image] = {}
        width = cols * self.cw + 2 * self.PAD
        height = rows * self.ch + 2 * self.PAD + self.BAR
        self.size = (width + 2 * self.PAD, height + 2 * self.PAD)
        self.origin = (2 * self.PAD, 2 * self.PAD + self.BAR)

    def color(self, style: tuple) -> tuple[int, int, int]:
        fg, bold, dim = style
        rgb = FOREGROUND if fg is None else (BRIGHT[fg - 8] if fg >= 8 else ANSI[fg])
        if dim:
            rgb = tuple((c * 55 + b * 45) // 100 for c, b in zip(rgb, WINDOW))
        return rgb

    def has_glyph(self, font: ImageFont.FreeTypeFont, char: str) -> bool:
        key = (id(font), char)
        if key not in self.glyphs:  # a missing glyph renders as the .notdef box
            self.glyphs[key] = char in " " or (
                bytes(font.getmask(char)) != bytes(font.getmask("\U0010fffd"))
            )
        return self.glyphs[key]

    def row_image(self, row: tuple) -> Image.Image:
        cached = self.row_cache.get(row)
        if cached is None:
            cached = Image.new("RGB", (self.cols * self.cw, self.ch), WINDOW)
            draw = ImageDraw.Draw(cached)
            col = 0
            while col < len(row):  # one draw call per run of equal style
                style = row[col][1]
                font = self.bold if style[1] else self.font
                if not self.has_glyph(font, row[col][0]):
                    end = col + 1
                    font = next(
                        (f for f in self.fallbacks if self.has_glyph(f, row[col][0])),
                        font,
                    )
                else:
                    end = col
                    while (
                        end < len(row)
                        and row[end][1] == style
                        and self.has_glyph(font, row[end][0])
                    ):
                        end += 1
                text = "".join(char for char, _ in row[col:end])
                if text.strip():
                    draw.text(
                        (col * self.cw, self.ch // 2),
                        text,
                        fill=self.color(style),
                        font=font,
                        anchor="lm",
                    )
                col = end
            self.row_cache[row] = cached
        return cached

    def frame(self, screen: Screen) -> Image.Image:
        image = Image.new("RGB", self.size, BACKGROUND)
        draw = ImageDraw.Draw(image)
        p = self.PAD
        right, bottom = self.size[0] - p, self.size[1] - p
        draw.rounded_rectangle((p, p, right, bottom), radius=10, fill=WINDOW)
        draw.rounded_rectangle((p, p, right, p + self.BAR), radius=10, fill=TITLE_BAR)
        draw.rectangle((p, p + self.BAR - 10, right, p + self.BAR), fill=TITLE_BAR)
        for i, rgb in enumerate([(243, 139, 168), (249, 226, 175), (166, 227, 161)]):
            cx, cy = p + 20 + i * 20, p + self.BAR // 2
            draw.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=rgb)
        draw.text(
            ((p + right) // 2, p + self.BAR // 2),
            screen.title or "chat",
            fill=self.color((None, False, True)),
            font=self.font,
            anchor="mm",
        )
        ox, oy = self.origin
        for y, row in enumerate(screen.cells):
            image.paste(self.row_image(tuple(row)), (ox, oy + y * self.ch))
        if screen.cursor_visible:
            x0, y0 = ox + screen.x * self.cw, oy + screen.y * self.ch
            draw.rectangle(
                (x0, y0 + 2, x0 + self.cw - 1, y0 + self.ch - 2), fill=FOREGROUND
            )
            char, style = screen.cells[screen.y][screen.x]
            if char.strip():
                draw.text(
                    (x0, y0 + self.ch // 2),
                    char,
                    fill=WINDOW,
                    font=self.bold if style[1] else self.font,
                    anchor="lm",
                )
        return image


def palette_image() -> Image.Image:
    """Theme colors and the anti-aliasing shades between them and the window."""
    colors = [BACKGROUND, WINDOW, TITLE_BAR]
    for rgb in [FOREGROUND, *ANSI[1:], BRIGHT[0]]:
        for step in range(1, 17):
            colors.append(tuple(w + (c - w) * step // 16 for c, w in zip(rgb, WINDOW)))
    palette = [value for rgb in colors[:256] for value in rgb]
    image = Image.new("P", (1, 1))
    image.putpalette(palette + [0] * (768 - len(palette)))
    return image


def positive_float(text: str) -> float:
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be greater than 0: {text}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cast")
    parser.add_argument("gif")
    parser.add_argument("--font-size", type=int, default=15)
    parser.add_argument(
        "--font-dir",
        type=Path,
        default=SYSTEM_FONT_DIR if SYSTEM_FONT_DIR.is_dir() else HERE / "fonts",
        help="directory with the DejaVu fonts",
    )
    parser.add_argument("--fps", type=positive_float, default=12.0)
    parser.add_argument(
        "--idle",
        type=float,
        default=1.5,
        help="longest pause in the GIF in seconds (default 1.5)",
    )
    parser.add_argument(
        "--speed", type=positive_float, default=1.0, help="playback speed factor"
    )
    parser.add_argument(
        "--status-speed",
        type=positive_float,
        default=8.0,
        help="playback speed while only the spinner line changes, e.g. while the "
        "chat reads the prompt (default 8)",
    )
    parser.add_argument(
        "--hold", type=float, default=3.0, help="seconds on the last frame"
    )
    args = parser.parse_args()

    lines = Path(args.cast).read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    events = [json.loads(line) for line in lines[1:] if line.strip()]
    screen = Screen(header["width"], header["height"])
    renderer = Renderer(screen.cols, screen.rows, args.font_size, args.font_dir)
    palette = palette_image()

    frames: list[Image.Image] = []
    times: list[float] = []
    clock, last_time, last_snapshot = 0.0, 0.0, None
    for index, (time, kind, data) in enumerate(events):
        speed = args.speed
        if kind == "o" and STATUS_LINE.match(data):
            speed *= args.status_speed
        clock += min(time - last_time, args.idle) / speed
        last_time = time
        if kind == "o":
            screen.feed(data)
        next_time = events[index + 1][0] if index + 1 < len(events) else None
        if next_time is not None and next_time - time < 1.0 / args.fps:
            continue  # coalesce output that arrives within one frame
        snapshot = screen.snapshot()
        if snapshot == last_snapshot:
            continue
        last_snapshot = snapshot
        frames.append(
            renderer.frame(screen).quantize(palette=palette, dither=Image.Dither.NONE)
        )
        times.append(clock)
    durations = [
        max(20, round((b - a) * 1000 / 10) * 10) for a, b in zip(times, times[1:])
    ]
    durations.append(round(args.hold * 1000))
    frames[0].save(
        args.gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=False,
        disposal=1,
    )
    size = Path(args.gif).stat().st_size / 1e6
    print(
        f"{args.gif}: {len(frames)} frames, {sum(durations) / 1000:.1f} s, {size:.1f} MB"
    )


if __name__ == "__main__":
    main()
