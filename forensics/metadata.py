"""
Exhibit: Metadata & Container Analysis
---------------------------------------
Inspects EXIF/XMP metadata, embedded thumbnails, and container-level
inconsistencies. None of this proves manipulation on its own, but absence
of expected fields, editor signatures, or thumbnail/image mismatches are
classic, well-documented low-level tamper signals used in real forensic
workflows (e.g. FotoForensics, JPEGsnoop-style analysis).

This module only reads what is already embedded in the file. No network
calls, no pretrained models, no external lookups.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image, ExifTags
from PIL.ExifTags import TAGS

# Software signatures commonly left by editing / generative tools.
# This is a heuristic watchlist, not a denylist -- presence is a flag to
# look closer, not proof of fakery (plenty of legitimate photos pass
# through Photoshop).
EDITOR_SIGNATURES = [
    "photoshop", "gimp", "lightroom", "affinity", "pixelmator",
    "snapseed", "facetune", "picsart",
]
GENERATIVE_SIGNATURES = [
    "midjourney", "stable diffusion", "dall", "dalle", "diffusers",
    "comfyui", "automatic1111", "invokeai", "runway", "nightcafe",
    "leonardo.ai", "deepfacelab", "faceswap",
]


@dataclass
class MetadataFinding:
    label: str
    detail: str
    severity: str  # "info" | "caution" | "flag"


@dataclass
class MetadataResult:
    exif_present: bool
    tag_count: int
    findings: list[MetadataFinding] = field(default_factory=list)
    raw_tags: dict[str, Any] = field(default_factory=dict)
    thumbnail_mismatch: bool = False
    thumbnail_diff_score: float | None = None
    score: float = 0.0  # 0 = no concern, 1 = high concern

    def to_dict(self) -> dict:
        return {
            "exif_present": self.exif_present,
            "tag_count": self.tag_count,
            "findings": [f.__dict__ for f in self.findings],
            "raw_tags": self.raw_tags,
            "thumbnail_mismatch": self.thumbnail_mismatch,
            "thumbnail_diff_score": self.thumbnail_diff_score,
            "score": round(self.score, 4),
        }


def _decode_exif(img: Image.Image) -> dict[str, Any]:
    raw = img.getexif()
    out: dict[str, Any] = {}
    if not raw:
        return out
    for tag_id, value in raw.items():
        tag = TAGS.get(tag_id, tag_id)
        if isinstance(value, bytes):
            try:
                value = value.decode(errors="replace")
            except Exception:
                value = repr(value)
        out[str(tag)] = value
    # Also pull the IFD extension blocks (GPS, etc.) where present.
    try:
        for ifd_id in (
            ExifTags.IFD.Exif,
            ExifTags.IFD.GPSInfo,
        ):
            ifd = raw.get_ifd(ifd_id)
            for tag_id, value in ifd.items():
                tag = ExifTags.GPSTAGS.get(tag_id) or TAGS.get(tag_id, tag_id)
                if isinstance(value, bytes):
                    try:
                        value = value.decode(errors="replace")
                    except Exception:
                        value = repr(value)
                out[str(tag)] = value
    except Exception:
        pass
    return out


def _check_thumbnail(img: Image.Image) -> tuple[bool, float | None]:
    """
    Compares the embedded EXIF thumbnail (if any) against a freshly
    generated thumbnail of the main image. A meaningful mismatch can
    indicate the image was edited *after* the thumbnail was generated
    (the thumbnail still shows the original scene) -- a well known
    artifact in real-world tamper cases.
    """
    info = img.info
    thumb_bytes = None
    if "exif" in info:
        try:
            exif_dict = img.getexif()
            thumb_bytes = exif_dict.get(0x501B)  # not always present this way
        except Exception:
            thumb_bytes = None

    # Pillow exposes the thumbnail via img.info only for some formats;
    # try the more reliable route through the raw EXIF thumbnail offset.
    try:
        if hasattr(img, "_getexif"):
            pass
        exif = img.getexif()
        thumb_data = None
        ifd_thumb = exif.get_ifd(ExifTags.IFD.IFD1) if hasattr(ExifTags, "IFD") else {}
        if ifd_thumb:
            # Pillow doesn't give us raw thumbnail bytes easily across
            # versions; fall back to PIL's documented thumbnail accessor.
            pass
    except Exception:
        pass

    try:
        from PIL import Image as _Image
        thumb = getattr(img, "thumbnail", None)
    except Exception:
        thumb = None

    # Practical approach: Pillow's `Image.info.get("thumbnail")` isn't
    # standardized, so we use the well-supported `ExifThumbnail` route
    # via piexif-free manual JPEG APP1 parsing for JPEGs only.
    if img.format != "JPEG":
        return False, None

    try:
        raw_bytes = img.info.get("exif")
        if not raw_bytes:
            return False, None
        # Locate thumbnail JPEG (SOI marker 0xFFD8) embedded after the
        # main EXIF IFD0 block -- standard EXIF thumbnail packaging.
        soi = raw_bytes.rfind(b"\xff\xd8")
        if soi == -1 or soi == 0:
            return False, None
        thumb_jpeg = raw_bytes[soi:]
        thumb_img = Image.open(io.BytesIO(thumb_jpeg)).convert("RGB")
    except Exception:
        return False, None

    try:
        main_small = img.convert("RGB").resize(thumb_img.size, Image.LANCZOS)
        a = np.asarray(main_small, dtype=np.float32)
        b = np.asarray(thumb_img, dtype=np.float32)
        diff = np.mean(np.abs(a - b)) / 255.0
        mismatch = diff > 0.12  # empirical threshold for "different scene/content"
        return mismatch, float(diff)
    except Exception:
        return False, None


def analyze(image_path: str) -> MetadataResult:
    img = Image.open(image_path)
    tags = _decode_exif(img)
    result = MetadataResult(exif_present=bool(tags), tag_count=len(tags), raw_tags=tags)

    findings: list[MetadataFinding] = []
    concern = 0.0

    if not tags:
        findings.append(MetadataFinding(
            "No EXIF metadata",
            "File contains no EXIF block. Common after re-encoding, "
            "screenshotting, messaging-app compression, or metadata "
            "stripping -- not proof of tampering by itself, but it "
            "removes the camera/software provenance trail an examiner "
            "would otherwise check.",
            "caution",
        ))
        concern += 0.25
    else:
        software = str(tags.get("Software", "")).lower()
        for sig in GENERATIVE_SIGNATURES:
            if sig in software:
                findings.append(MetadataFinding(
                    "Generative tool signature",
                    f"Software tag references a generative/synthesis tool: '{tags.get('Software')}'.",
                    "flag",
                ))
                concern += 0.6
                break
        else:
            for sig in EDITOR_SIGNATURES:
                if sig in software:
                    findings.append(MetadataFinding(
                        "Editing software signature",
                        f"Software tag indicates editing software: '{tags.get('Software')}'.",
                        "caution",
                    ))
                    concern += 0.15
                    break

        # Timestamp consistency: DateTimeOriginal vs DateTime (modify date)
        dt_orig = tags.get("DateTimeOriginal")
        dt_mod = tags.get("DateTime")
        if dt_orig and dt_mod and dt_orig != dt_mod:
            findings.append(MetadataFinding(
                "Timestamp divergence",
                f"Capture time ({dt_orig}) differs from modify time ({dt_mod}). "
                "Expected after any edit -- flagged for context, not as a verdict.",
                "info",
            ))
            concern += 0.05

        if "Make" not in tags and "Model" not in tags:
            findings.append(MetadataFinding(
                "No camera make/model",
                "No camera hardware identifiers present in metadata.",
                "info",
            ))
            concern += 0.05

    mismatch, diff_score = _check_thumbnail(img)
    result.thumbnail_mismatch = mismatch
    result.thumbnail_diff_score = diff_score
    if mismatch:
        findings.append(MetadataFinding(
            "Thumbnail / image mismatch",
            f"Embedded EXIF thumbnail differs substantially from the main "
            f"image content (normalized diff {diff_score:.3f}). This is a "
            "classic signature of post-capture editing that left a stale "
            "thumbnail behind.",
            "flag",
        ))
        concern += 0.5

    result.findings = findings
    result.score = float(np.clip(concern, 0.0, 1.0))
    return result
