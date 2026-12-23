import json
from pathlib import Path
import re
import struct
from typing import Any
import zlib
from PIL import ExifTags, Image
from app.models.schemas import ForensicFinding, SeverityLevel
from app.utils.image_validation import get_exif_orientation, oriented_size

try:
    import c2pa as _c2pa  # type: ignore[import-not-found]
except Exception:
    _c2pa = None


_EDITING_SOFTWARE_KEYWORDS = (
    "photoshop",
    "gimp",
    "lightroom",
    "affinity",
    "snapseed",
    "picsart",
    "canva",
    "pixelmator",
    "midjourney",
    "stable diffusion",
    "dall-e",
    "firefly",
    "chatgpt",
    "openai",
    "gpt-image",
    "gemini",
    "imagen",
    "comfyui",
    "automatic1111",
    "sdxl",
    "flux",
)

_AI_GENERATOR_KEYWORDS = (
    "midjourney",
    "stable diffusion",
    "dall-e",
    "firefly",
    "chatgpt",
    "openai",
    "gpt-image",
    "gemini",
    "imagen",
    "comfyui",
    "automatic1111",
    "sdxl",
    "flux",
)

_AI_SOURCE_TYPES = {"trainedalgorithmicmedia", "compositewithtrainedalgorithmicmedia"}
_DIGITAL_SOURCE_RE = re.compile(r"digitalsourcetype/([A-Za-z]+)", re.IGNORECASE)
_CREATOR_TOOL_RE = re.compile(r"<(?:xmp:CreatorTool|tiff:Software)[^>]*>([^<]{1,120})<", re.IGNORECASE)
_XMP_HEADER = b"http://ns.adobe.com/xap/1.0/\x00"
_MAX_CHUNK_TEXT_BYTES = 512 * 1024
_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _safe_exif_value(value: Any) -> Any:
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="replace").strip("\x00")
        except Exception:
            return f"<bytes:{len(value)}>"
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _short_source_type(uri: str | None) -> str:
    if not uri:
        return ""
    return uri.rstrip("/").rsplit("/", 1)[-1]


def _extract_c2pa_provenance(image_path: Path) -> dict[str, Any]:
    """Read and cryptographically validate C2PA Content Credentials via c2pa-python when available."""
    if _c2pa is None:
        return {"present": False, "sdk_available": False}

    try:
        with _c2pa.Reader(str(image_path)) as reader:
            raw_json = reader.json()
        data = json.loads(raw_json)
    except Exception as exc:
        # ManifestNotFound is the normal case for images without JUMBF/C2PA.
        if "manifestnotfound" in type(exc).__name__.lower() or "no jumbf" in str(exc).lower():
            return {"present": False, "sdk_available": True}
        return {
            "present": False,
            "sdk_available": True,
            "error": f"{type(exc).__name__}: {str(exc)[:200]}",
        }

    manifests = data.get("manifests") or {}
    active_label = data.get("active_manifest")
    active = manifests.get(active_label, {}) if active_label else {}
    validation_state = str(data.get("validation_state") or "Unknown")
    val_statuses = data.get("validation_status") or []
    val_codes = sorted({str(s.get("code")) for s in val_statuses if isinstance(s, dict) and s.get("code")})
    signature_trusted = validation_state == "Trusted" or (
        validation_state == "Valid" and "signingCredential.untrusted" not in val_codes
    )

    sig_info = active.get("signature_info") or {}
    issuer = sig_info.get("issuer")
    common_name = sig_info.get("common_name")
    signed_at = sig_info.get("time")

    claim_gen = active.get("claim_generator")
    if not claim_gen:
        cg_info = active.get("claim_generator_info") or []
        if cg_info and isinstance(cg_info[0], dict):
            claim_gen = cg_info[0].get("name")

    software_agents: list[str] = []
    source_types: list[str] = []
    actions_summary: list[dict[str, str]] = []

    # Inspect ALL manifests in the provenance chain so outer edits ("Added visible watermark")
    # do not mask earlier trainedAlgorithmicMedia / compositeWithTrainedAlgorithmicMedia assertions.
    for m_data in manifests.values():
        if not isinstance(m_data, dict):
            continue
        for assertion in m_data.get("assertions") or []:
            if not isinstance(assertion, dict):
                continue
            label = str(assertion.get("label") or "")
            if not label.startswith("c2pa.actions"):
                continue
            for act in (assertion.get("data") or {}).get("actions") or []:
                if not isinstance(act, dict):
                    continue
                act_name = str(act.get("action") or "")
                dst_raw = act.get("digitalSourceType")
                dst_short = _short_source_type(str(dst_raw)) if dst_raw else ""
                if dst_short and dst_short not in source_types:
                    source_types.append(dst_short)

                agent = act.get("softwareAgent")
                if isinstance(agent, dict):
                    agent_name = str(agent.get("name") or "").strip()
                    agent_ver = str(agent.get("version") or "").strip()
                    agent_str = f"{agent_name} ({agent_ver})" if agent_name and agent_ver else agent_name
                elif isinstance(agent, str):
                    agent_str = agent.strip()
                else:
                    agent_str = ""
                if agent_str and agent_str not in software_agents:
                    software_agents.append(agent_str)

                entry: dict[str, str] = {"action": act_name}
                if dst_short:
                    entry["digital_source_type"] = dst_short
                if act.get("description"):
                    entry["description"] = str(act["description"])[:120]
                actions_summary.append(entry)

    st_lower = {s.lower() for s in source_types}
    return {
        "present": True,
        "sdk_available": True,
        "validation_state": validation_state,
        "signature_trusted": signature_trusted,
        "validation_codes": val_codes,
        "manifest_count": len(manifests),
        "issuer": issuer,
        "common_name": common_name,
        "claim_generator": claim_gen,
        "signed_at": signed_at,
        "software_agents": software_agents,
        "digital_source_types": source_types,
        "has_ai_trained_media": "trainedalgorithmicmedia" in st_lower,
        "has_ai_composite": "compositewithtrainedalgorithmicmedia" in st_lower,
        "actions": actions_summary[:12],
    }


def _extract_png_text_chunks(data: bytes) -> tuple[list[str], list[str], bool]:
    """Parse PNG tEXt/iTXt/zTXt chunks and detect caBX without touching IDAT pixel bytes."""
    keys: list[str] = []
    texts: list[str] = []
    has_cabx = False
    if not data.startswith(_PNG_SIG):
        return keys, texts, has_cabx

    pos = 8
    total = len(data)
    while pos + 8 <= total:
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        start = pos + 8
        end = start + length
        if end > total:
            break
        if ctype == b"caBX":
            has_cabx = True
        elif ctype in (b"tEXt", b"iTXt", b"zTXt") and length <= _MAX_CHUNK_TEXT_BYTES:
            payload = data[start:end]
            nul = payload.find(b"\x00")
            if nul > 0:
                key = payload[:nul].decode("latin1", errors="replace").strip()
                rest = payload[nul + 1 :]
                text = ""
                if ctype == b"tEXt":
                    text = rest.decode("latin1", errors="replace")
                elif ctype == b"zTXt" and len(rest) >= 2 and rest[0] == 0:
                    try:
                        text = zlib.decompress(rest[1:], bufsize=_MAX_CHUNK_TEXT_BYTES)[:_MAX_CHUNK_TEXT_BYTES].decode(
                            "utf-8", errors="replace"
                        )
                    except Exception:
                        text = ""
                elif ctype == b"iTXt" and len(rest) >= 2:
                    comp_flag = rest[0]
                    # Skip compression_flag (1), compression_method (1), language_tag\0, translated_keyword\0
                    sub = rest[2:]
                    n1 = sub.find(b"\x00")
                    if n1 >= 0:
                        sub = sub[n1 + 1 :]
                        n2 = sub.find(b"\x00")
                        if n2 >= 0:
                            body = sub[n2 + 1 :]
                            if comp_flag == 1:
                                try:
                                    body = zlib.decompress(body, bufsize=_MAX_CHUNK_TEXT_BYTES)[:_MAX_CHUNK_TEXT_BYTES]
                                except Exception:
                                    body = b""
                            text = body.decode("utf-8", errors="replace")
                if key:
                    keys.append(key)
                if text:
                    texts.append(text[:4000])
        elif ctype == b"IEND":
            break
        pos = end + 4
    return keys, texts, has_cabx


def _extract_jpeg_xmp_and_jumbf(data: bytes) -> tuple[list[str], bool]:
    """Parse JPEG APP1 XMP segments and detect APP11 JUMBF marker before SOS scan data."""
    xmp_texts: list[str] = []
    has_jumbf_marker = False
    if not data.startswith(b"\xff\xd8"):
        return xmp_texts, has_jumbf_marker

    pos = 2
    total = len(data)
    while pos + 4 <= total:
        if data[pos] != 0xFF:
            break
        while pos < total and data[pos] == 0xFF:
            pos += 1
        if pos >= total:
            break
        marker = data[pos]
        pos += 1
        if marker in (0xD9, 0xDA):  # EOI or SOS (start of image scan bytes)
            break
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            continue
        if pos + 2 > total:
            break
        seg_len = struct.unpack(">H", data[pos : pos + 2])[0]
        if seg_len < 2 or pos + seg_len > total:
            break
        payload = data[pos + 2 : pos + seg_len]
        if marker == 0xEB:  # APP11 (JUMBF / C2PA)
            has_jumbf_marker = True
        elif marker == 0xE1 and payload.startswith(_XMP_HEADER) and len(payload) <= _MAX_CHUNK_TEXT_BYTES:
            xmp_texts.append(payload[len(_XMP_HEADER) :].decode("utf-8", errors="replace")[:8000])
        pos += seg_len
    return xmp_texts, has_jumbf_marker


def _extract_container_metadata(image_path: Path, fmt: str) -> dict[str, Any]:
    """Extract XMP / PNG text chunk provenance strictly from metadata segments (never pixel bytes)."""
    data = image_path.read_bytes()
    text_keys: list[str] = []
    texts: list[str] = []
    has_jumbf_box = False

    if fmt == "PNG":
        text_keys, texts, has_jumbf_box = _extract_png_text_chunks(data)
    elif fmt in ("JPEG", "JPG"):
        texts, has_jumbf_box = _extract_jpeg_xmp_and_jumbf(data)
        if texts:
            text_keys.append("XMP")

    combined = "\n".join(texts)
    combined_lower = combined.lower()
    source_types = sorted({m.group(1) for m in _DIGITAL_SOURCE_RE.finditer(combined)})
    creator_tools = sorted({m.group(1).strip() for m in _CREATOR_TOOL_RE.finditer(combined)})
    software_hints = sorted({kw for kw in _EDITING_SOFTWARE_KEYWORDS if kw in combined_lower})
    ai_hints = [kw for kw in software_hints if kw in _AI_GENERATOR_KEYWORDS]

    present = bool(text_keys or source_types or creator_tools or software_hints)
    return {
        "present": present,
        "has_jumbf_marker": has_jumbf_box,
        "text_keys": text_keys[:20],
        "digital_source_types": source_types,
        "creator_tools": creator_tools[:5],
        "software_hints": software_hints,
        "ai_generator_hints": ai_hints,
        "has_ai_source_type": any(s.lower() in _AI_SOURCE_TYPES for s in source_types),
    }


def extract_metadata(image_path: Path) -> tuple[dict[str, Any], list[ForensicFinding]]:
    """Extract EXIF, C2PA Content Credentials, XMP/PNG chunks, dimensions, and color profile."""
    findings: list[ForensicFinding] = []
    with Image.open(image_path) as img:
        fmt = (img.format or "UNKNOWN").upper()
        raw_width, raw_height = img.size
        orientation = get_exif_orientation(img)
        width, height = oriented_size(raw_width, raw_height, orientation)
        color_mode = img.mode
        icc_profile = img.info.get("icc_profile")
        color_profile = f"ICC profile present ({len(icc_profile)} bytes)" if icc_profile else "No embedded ICC profile"

        raw_exif = img.getexif()
        exif_dict: dict[str, Any] = {}
        for tag_id, val in raw_exif.items():
            tag_name = str(ExifTags.TAGS.get(tag_id, tag_id))
            exif_dict[tag_name] = _safe_exif_value(val)

        # Check GPS IFD presence without exposing sensitive coordinates unnecessarily
        has_gps = False
        try:
            gps_ifd = raw_exif.get_ifd(0x8825)
            has_gps = bool(gps_ifd)
        except Exception:
            has_gps = False

    camera_make = exif_dict.get("Make")
    camera_model = exif_dict.get("Model")
    software = exif_dict.get("Software")
    datetime_orig = exif_dict.get("DateTimeOriginal") or exif_dict.get("DateTime")

    c2pa_info = _extract_c2pa_provenance(image_path)
    container_info = _extract_container_metadata(image_path, fmt)

    metadata_payload: dict[str, Any] = {
        "format": fmt,
        "width": width,
        "height": height,
        "megapixels": round((width * height) / 1_000_000, 3),
        "color_mode": color_mode,
        "color_profile": color_profile,
        "has_exif": bool(exif_dict),
        "exif_tag_count": len(exif_dict),
        "camera_make": camera_make,
        "camera_model": camera_model,
        "software": software,
        "datetime": datetime_orig,
        "has_gps": has_gps,
        "exif_tags": exif_dict,
        "exif_orientation": orientation,
        "c2pa": c2pa_info,
        "container_metadata": container_info,
    }

    # Finding 1: Dimensions & Color Profile
    findings.append(
        ForensicFinding(
            module="metadata",
            indicator_name="Image Dimensions & Color Profile",
            observed_result=f"{width}x{height} ({fmt}), mode={color_mode}, {color_profile}",
            interpretation="Baseline container geometry and color space characteristics extracted.",
            severity=SeverityLevel.info,
            limitations="Standard dimensions or color profiles alone do not distinguish authentic from synthetic images.",
            details={
                "width": width,
                "height": height,
                "format": fmt,
                "color_mode": color_mode,
                "color_profile": color_profile,
            },
        )
    )

    # Finding 2: EXIF Presence & Camera Provenance
    if not exif_dict:
        findings.append(
            ForensicFinding(
                module="metadata",
                indicator_name="EXIF Metadata Presence",
                observed_result="No EXIF metadata tags found.",
                interpretation="Missing EXIF metadata is common in AI-generated images, screenshots, and web-recompressed uploads.",
                severity=SeverityLevel.low,
                limitations="Social media platforms, messaging apps, and privacy tools routinely strip EXIF from authentic photos.",
                details={"has_exif": False},
            )
        )
    else:
        cam_desc = f"{camera_make or 'Unknown'} {camera_model or ''}".strip()
        findings.append(
            ForensicFinding(
                module="metadata",
                indicator_name="EXIF Metadata & Camera Provenance",
                observed_result=f"{len(exif_dict)} EXIF tags present; Camera={cam_desc}; Timestamp={datetime_orig or 'N/A'}",
                interpretation="Embedded camera metadata is present, which provides supporting provenance context.",
                severity=SeverityLevel.info,
                limitations="EXIF tags can be forged, copied, or altered using metadata editors and must not be treated as proof.",
                details={"camera": cam_desc, "datetime": datetime_orig, "has_gps": has_gps},
            )
        )

    # Finding 3: Editing / Generation Software Tag
    if software:
        sw_lower = str(software).lower()
        is_editor = any(kw in sw_lower for kw in _EDITING_SOFTWARE_KEYWORDS)
        findings.append(
            ForensicFinding(
                module="metadata",
                indicator_name="Software Signature in Metadata",
                observed_result=f"Software tag: {software}",
                interpretation=(
                    "Known image-editing or generative software signature detected in metadata."
                    if is_editor
                    else "Software tag present in metadata."
                ),
                severity=SeverityLevel.medium if is_editor else SeverityLevel.info,
                limitations="Software tags may reflect benign post-processing (resizing/color grading) or can be stripped/spoofed.",
                details={"software": str(software), "editing_keyword_match": is_editor},
            )
        )

    # Finding 4: C2PA Content Credentials (cryptographic manifest check)
    if c2pa_info.get("present"):
        v_state = c2pa_info.get("validation_state", "Unknown")
        issuer = c2pa_info.get("issuer") or "Unknown"
        agents = ", ".join(c2pa_info.get("software_agents") or []) or (c2pa_info.get("claim_generator") or "N/A")
        st_list = ", ".join(c2pa_info.get("digital_source_types") or []) or "none listed"
        trusted = bool(c2pa_info.get("signature_trusted"))
        trust_note = "trusted CA" if trusted else "signing cert untrusted (no local CA trust list configured)"

        if v_state == "Invalid":
            c2pa_sev = SeverityLevel.medium
            c2pa_interp = (
                "C2PA manifest signature or binding validation failed, which may indicate tampering after signing."
            )
        elif c2pa_info.get("has_ai_trained_media") or c2pa_info.get("has_ai_composite"):
            c2pa_sev = SeverityLevel.medium
            c2pa_interp = (
                "C2PA provenance chain declares AI-generated or AI-composited content "
                f"(validation_state={v_state}; {trust_note})."
            )
        else:
            c2pa_sev = SeverityLevel.info
            c2pa_interp = f"C2PA Content Credentials present (validation_state={v_state}; {trust_note})."

        findings.append(
            ForensicFinding(
                module="metadata",
                indicator_name="C2PA Content Credentials",
                observed_result=(
                    f"state={v_state} ({trust_note}); issuer={issuer}; generator={agents}; "
                    f"source_types={st_list}; manifests={c2pa_info.get('manifest_count', 1)}"
                ),
                interpretation=c2pa_interp,
                severity=c2pa_sev,
                limitations=(
                    "C2PA manifests are stripped by most social media platforms, messaging apps, and screenshots. "
                    "Without a configured root CA trust store, 'signingCredential.untrusted' means manifest "
                    "structure/integrity checked out, but issuer certificate trust was not verified externally."
                ),
                details=c2pa_info,
            )
        )

    # Finding 5: XMP & PNG container text chunk provenance
    if container_info.get("present"):
        parts = []
        if container_info.get("text_keys"):
            parts.append(f"keys={','.join(container_info['text_keys'][:6])}")
        if container_info.get("digital_source_types"):
            parts.append(f"source_types={','.join(container_info['digital_source_types'])}")
        if container_info.get("creator_tools"):
            parts.append(f"creator={','.join(container_info['creator_tools'][:3])}")
        if container_info.get("software_hints"):
            parts.append(f"software_hints={','.join(container_info['software_hints'][:6])}")

        if container_info.get("has_ai_source_type") or container_info.get("ai_generator_hints"):
            cm_sev = SeverityLevel.medium
            cm_interp = (
                "Unverified XMP/container metadata declares an AI generation tool or AI DigitalSourceType claim."
            )
        elif container_info.get("software_hints"):
            cm_sev = SeverityLevel.low
            cm_interp = "Container metadata mentions image-editing software (may reflect routine post-processing)."
        else:
            cm_sev = SeverityLevel.info
            cm_interp = "Container XMP/text metadata extracted for provenance context."

        findings.append(
            ForensicFinding(
                module="metadata",
                indicator_name="XMP & Container Metadata Provenance",
                observed_result="; ".join(parts) if parts else "Container metadata present.",
                interpretation=cm_interp,
                severity=cm_sev,
                limitations=(
                    "XMP and PNG text chunks are unverified metadata claims that can be edited, forged, or stripped "
                    "during re-saving and social-media sharing."
                ),
                details=container_info,
            )
        )

    return metadata_payload, findings
