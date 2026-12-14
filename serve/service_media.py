"""Service's media reports: the counters /v1/status and /metrics read, and the --debug lines of a request's images and
videos."""
from __future__ import annotations

from serve.engine.image_source import source_kind
from serve.engine.vision_lines import image_line, video_line


class ServiceMedia:
    """The media half of a request: the counts, the refusals, and one --debug line per image and video."""

    def _count_media(self, images: int, tokens: int, videos: int = 0, video_tokens: int = 0) -> None:
        """One request's media, counted for /metrics and /v1/status: how many arrived, how many the cache answered,
        the tokens the prompt got, and the encoder's time over the pictures."""
        said = getattr(self.vision, "report", None)
        infos = said() if callable(said) else []
        hits = sum(1 for i in infos if i.hit)
        seconds = sum(i.ms for i in infos) / 1000.0
        with self.status_lock:
            self.media_stats["images"] += images
            self.media_stats["image_hits"] += hits
            self.media_stats["image_tokens"] += tokens
            self.media_stats["videos"] += videos
            self.media_stats["video_tokens"] += video_tokens
            if seconds > 0:                              # a request of nothing but hits encodes nothing to time
                self.media_stats["last_ms"] = round(sum(i.ms for i in infos), 1)
            self.prom.record_image(images=images, hits=hits, tokens=tokens, seconds=seconds,
                                   videos=videos, video_tokens=video_tokens)

    def _note_refusal(self, asked: int, failed: int | None = None) -> None:
        """Pictures a request asked for and did not get. `asked` counts in the image total too, so that total does not
        depend on success; `failed` (every one by default) is the part that did not arrive."""
        if not asked:
            return
        failed = asked if failed is None else max(0, min(asked, failed))
        with self.status_lock:
            self.media_stats["images"] += asked
            self.media_stats["image_refusals"] += failed
            self.prom.record_image(images=asked, hits=0, tokens=0, seconds=0.0, refusals=failed)

    def _debug_images(self, media, datas, read_ms=None, refused=False, video_read_ms=None) -> None:
        """--debug: one line per image and per video of the request: what the encoder was given, and what it cost.
        The source's own path or URL stays out of it, as it stays out of every line. A refused request marks the media
        that never got a figure: the ones with figures were encoded, and cost time."""
        said = getattr(self.vision, "report", None)
        infos = said() if callable(said) else []
        said = getattr(self.vision, "videos_report", None)
        vinfos = said() if callable(said) else []
        ki = kv = 0
        for item, data in zip(media, datas):
            kind = source_kind(item["source"])
            if item["type"] == "image":
                info = infos[ki] if ki < len(infos) else None
                ms = read_ms[ki] if read_ms is not None and ki < len(read_ms) else None
                ki += 1
                lines = image_line(ki, kind, data, info, ms, refused and info is None)
            else:
                info = vinfos[kv] if kv < len(vinfos) else None
                ms = video_read_ms[kv] if video_read_ms is not None and kv < len(video_read_ms) else None
                kv += 1
                lines = video_line(kv, kind, data, info, ms, refused and info is None)
            for line in lines:
                print(line, flush=True)

    def _debug_unread(self, media, datas, failed=None) -> None:
        """--debug: the lines of a request whose sources could not be read. Nothing is known of a picture that was never
        read: no bytes, no header, no figures, so every field that would come from it says ?. `failed` is the index in
        the request's images of the picture that could not be read, when the reader says which one; None marks them all."""
        k = kv = 0
        for i, item in enumerate(media):
            kind = source_kind(item["source"])
            data = datas[i] if i < len(datas) else None
            if item["type"] == "image":
                k += 1
                refuse = failed is None or failed == k - 1
                lines = image_line(k, kind, data, None, None, refuse)
            else:
                kv += 1
                lines = video_line(kv, kind, data, None, None, failed is None)
            for line in lines:
                print(line, flush=True)
