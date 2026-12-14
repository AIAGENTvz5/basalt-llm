"""What an image or video was, for a --debug line: its bytes' format and stored size, the encoder's reply, and the line
itself. A line never names the source's path or URL."""
from __future__ import annotations

import os
from typing import NamedTuple


# -------------------------------------------------------------------------------------- what an image is, for a log line
class ImageInfo(NamedTuple):
    """One image's figures for the debug line: the encoder's token count, grid and time, whether it encoded it now, a
    short digest of the rows it published, and the canvas in pixels for a model that places no merged grid."""
    tokens: int
    nx: int
    ny: int
    ms: float
    hit: bool
    digest: str = ""
    fit: tuple[int, int] | None = None


class VideoInfo(NamedTuple):
    """One video's figures for the debug line: its records, its rows, its token count, the last frame's time and the
    encoder's time."""
    groups: int
    rows: int
    tokens: int
    seconds: float
    ms: float
    hit: bool
    digest: str = ""


class Encoded(NamedTuple):
    """An `OK <n> <nx> <ny> <ms> [k=v ...]` reply: its token count, grid, time and any named fields after them."""
    tokens: int
    nx: int
    ny: int
    ms: float
    fields: dict


_FORMATS = ((b"\xff\xd8\xff", "JPEG"), (b"\x89PNG\r\n\x1a\n", "PNG"), (b"GIF87a", "GIF"), (b"GIF89a", "GIF"),
            (b"BM", "BMP"), (b"II*\x00", "TIFF"), (b"MM\x00*", "TIFF"), (b"qoif", "QOI"))


def image_format(data: bytes) -> str:
    """The format of an image's bytes, from its first bytes: JPEG, PNG, GIF, BMP, WEBP, TIFF, AVIF, HEIF, QOI or PPM.
    "other" for anything else. For a log line, not a decoder."""
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    for magic, name in _FORMATS:
        if data.startswith(magic):
            return name
    if len(data) >= 12 and data[4:8] == b"ftyp":
        if data[8:12] in (b"avif", b"avis"):
            return "AVIF"
        if data[8:12] in (b"heic", b"heix", b"mif1", b"msf1", b"hevc", b"hevx"):
            return "HEIF"
    if data[:2] == b"P6":
        return "PPM"
    return "other"


def stored_size(data: bytes) -> tuple[int, int] | None:
    """The width and height an image's own header states, for PNG, GIF, BMP and JPEG (the format as stored, before any
    EXIF turn); None for another format, or a header this cannot read."""
    try:
        if data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR" and len(data) >= 24:
            return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
        if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
            return int.from_bytes(data[6:8], "little"), int.from_bytes(data[8:10], "little")
        if data[:2] == b"BM" and len(data) >= 26:
            return (abs(int.from_bytes(data[18:22], "little", signed=True)),
                    abs(int.from_bytes(data[22:26], "little", signed=True)))
        if data[:3] == b"\xff\xd8\xff":          # a JPEG's frame header, past its other segments
            i = 2
            while i + 9 < len(data):
                if data[i] != 0xFF:
                    i += 1
                    continue
                marker = data[i + 1]
                if marker == 0x01 or 0xD0 <= marker <= 0xD8:
                    i += 2
                    continue
                if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                    return int.from_bytes(data[i + 7:i + 9], "big"), int.from_bytes(data[i + 5:i + 7], "big")
                seg = int.from_bytes(data[i + 2:i + 4], "big")
                if seg < 2:
                    return None
                i += 2 + seg
    except (IndexError, ValueError):
        return None
    return None


def parse_ok(line: str) -> Encoded | None:
    """One ENC reply as Encoded; None for a line that is not one (an `ERR ...`, or a reply this cannot read)."""
    w = line.split()
    if len(w) < 5 or w[0] != "OK":
        return None
    try:
        return Encoded(int(w[1]), int(w[2]), int(w[3]), float(w[4]),
                       dict((x.split("=", 1) for x in w[5:] if "=" in x)))
    except ValueError:
        return None


def sve_grid(blob: bytes) -> tuple[int, int] | None:
    """An embeddings file's grid (nx, ny) from its own header: the cache's answer names no grid of its own."""
    if len(blob) < 20 or blob[:4] != b"SVE1":
        return None
    return int.from_bytes(blob[8:12], "little"), int.from_bytes(blob[12:16], "little")


def video_info(line: str) -> VideoInfo | None:
    """A video reply's `OK <groups> <nx> <ny> <ms> <time,...>` as VideoInfo; None for a line this cannot read."""
    w = line.split()
    if len(w) < 6 or w[0] != "OK":
        return None
    try:
        groups, nx, ny, ms = int(w[1]), int(w[2]), int(w[3]), float(w[4])
        times = [float(t) for t in w[5].split(",") if t]
    except ValueError:
        return None
    rows = nx * ny
    return VideoInfo(groups, rows, groups * rows, times[-1] if times else 0.0, ms, False)


def fitted_size(fields: dict) -> tuple[int, int] | None:
    """A reply's `fit=WxH`: the canvas an encoder read a picture at, which is what a model that places no merged grid
    has to report. None for no field, or one this cannot read."""
    w, sep, h = fields.get("fit", "").partition("x")
    try:
        if sep and int(w) > 0 and int(h) > 0:
            return int(w), int(h)
    except ValueError:
        pass
    return None


def image_canvas(info: ImageInfo | None) -> tuple[int, int] | None:
    """The canvas the encoder kept, in pixels: a merged grid's cells (32 pixels each), or the size the encoder read the
    picture at. None when the encoder reported neither."""
    if info is None:
        return None
    if info.nx and info.ny:
        return info.nx * 32, info.ny * 32
    return info.fit


def kept_percent(size: tuple[int, int] | None, canvas: tuple[int, int] | None) -> int | None:
    """The share of the picture's own pixels the canvas holds, in percent; None without a stored size or a canvas. Above
    100 the canvas is larger than the picture, and below 100 it is smaller: both are the encoder's doing."""
    if not size or size[0] <= 0 or size[1] <= 0 or not canvas:
        return None
    return round(canvas[0] * canvas[1] * 100 / (size[0] * size[1]))


def strip_scratch(text: str, folder) -> str:
    """An encoder's message without our scratch folder's path: a client is not told where our files are."""
    prefix = str(folder)
    return text.replace(prefix + os.sep, "").replace(prefix, "").strip()


def image_line(n: int, kind: str, data: bytes | None, info: ImageInfo | None, read_ms: float | None = None,
               refused: bool = False) -> list:
    """One image's lines for --debug: what the encoder was given, what it cost, and a warning when the canvas keeps
    less than half of the picture's pixels or more than twice as many. The source's own path or URL stays out of them.
    `data` None: the source was never read, so its bytes and header are unknown."""
    size, canvas = (stored_size(data) if data is not None else None), image_canvas(info)
    if info is None:                                    # no figure came back: say so, do not invent one
        shown, tokens, cache = "?", "?", "?"
    else:
        shown = f"{canvas[0]}x{canvas[1]}" if canvas else ("seq" if info.tokens else "?")
        tokens, cache = str(info.tokens), ("hit" if info.hit else "new")
    fields = [f"[server] image {n}", f"src={kind}", f"bytes={len(data) if data is not None else '?'}",
              f"format={image_format(data) if data is not None else '?'}",
              f"size={f'{size[0]}x{size[1]}' if size else '?'}", f"canvas={shown}", f"tokens={tokens}",
              f"cache={cache}"]
    if read_ms is not None:
        fields.append(f"read_ms={read_ms:.1f}")
    fields.append(f"ms={info.ms if info else 0.0:.1f}")
    kept = kept_percent(size, canvas)                     # one header read for the line and the share
    if kept is not None and kept != 100:
        fields.append(f"scaled={kept}%")
    if info is not None and info.digest:
        fields.append(f"digest={info.digest}")
    if refused:
        fields.append("status=refused")
    lines = [" ".join(fields)]
    if kept is not None and info is not None and kept < 50:
        lines.append(f"[server] warning: image {n} is {size[0]}x{size[1]} and the canvas keeps {kept}% of its pixels "
                     f"({canvas[0]}x{canvas[1]}); fine detail in it may be lost")
    elif kept is not None and info is not None and kept > 200:
        lines.append(f"[server] warning: image {n} is {size[0]}x{size[1]} and the canvas is "
                     f"{canvas[0]}x{canvas[1]}, {kept}% of its pixels; the extra tokens add no detail")
    return lines


def video_line(n: int, kind: str, data: bytes | None, info: VideoInfo | None, read_ms: float | None = None,
               refused: bool = False) -> list:
    """One video's line for --debug: its records, rows, tokens, last group's time, and the server's and encoder's time."""
    if info is None:
        groups = rows = tokens = seconds = cache = "?"
        ms = 0.0
    else:
        groups, rows, tokens, seconds = str(info.groups), str(info.rows), str(info.tokens), f"{info.seconds:.2f}"
        cache, ms = ("hit" if info.hit else "new"), info.ms
    fields = [f"[server] video {n}", f"src={kind}", f"bytes={len(data) if data is not None else '?'}",
              f"groups={groups}", f"rows={rows}", f"tokens={tokens}", f"seconds={seconds}", f"cache={cache}"]
    if read_ms is not None:
        fields.append(f"read_ms={read_ms:.1f}")
    fields.append(f"ms={ms:.1f}")
    if info is not None and info.digest:
        fields.append(f"digest={info.digest}")
    if refused:
        fields.append("status=refused")
    return [" ".join(fields)]
