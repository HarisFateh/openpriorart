"""Stream documents out of one weekly "EP full-text data" delivery.

A weekly delivery (e.g. ``EPRTBJV2025000050001001.zip``) holds one small ZIP per
document under ``DOC/<folder>/``, where the folder encodes the publication type
(``EPNWA1``, ``EPNWA2``, ``EPNWA3``, ``EPNWB1``, ...). Each inner ZIP holds the
document XML, a ``TOC.xml``, a PDF and images. Only the document XML is read,
straight from the archive: nothing is unpacked to disk.

Older deliveries (before 2023) are TAR files; support for those will follow.
"""

from __future__ import annotations

import logging
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .parse import parse_ep_xml

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DocEntry:
    """One document inside a weekly delivery."""

    folder: str  # e.g. "EPNWA1"
    member: str  # path of the inner ZIP inside the weekly ZIP


def list_documents(weekly_zip: str | Path, folders: Iterable[str] | None = None) -> list[DocEntry]:
    """List the per-document ZIPs in a weekly delivery, optionally only some folders."""
    wanted = set(folders) if folders else None
    entries = []
    with zipfile.ZipFile(weekly_zip) as outer:
        for name in outer.namelist():
            parts = name.split("/")
            if len(parts) < 3 or not name.lower().endswith(".zip"):
                continue
            folder = parts[-2]
            if wanted is None or folder in wanted:
                entries.append(DocEntry(folder=folder, member=name))
    return entries


def _read_document_xml(inner: zipfile.ZipFile) -> bytes | None:
    for name in inner.namelist():
        lower = name.lower()
        if lower.endswith(".xml") and not lower.endswith("toc.xml"):
            return inner.read(name)
    return None


def iter_documents(
    weekly_zip: str | Path,
    folders: Iterable[str] | None = None,
    limit: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield one parsed record per document in a weekly delivery.

    Parse errors are logged and the document is yielded as a stub with an
    ``error`` field, so a single bad file never stops a run and the error count
    ends up in the data-quality report.
    """
    entries = list_documents(weekly_zip, folders)
    delivery = Path(weekly_zip).name
    with zipfile.ZipFile(weekly_zip) as outer:
        for i, entry in enumerate(entries):
            if limit is not None and i >= limit:
                break
            stub = {
                "source_delivery": delivery,
                "source_folder": entry.folder,
                "source_member": entry.member,
            }
            try:
                # The inner ZIP is opened as a seekable stream; its PDF and
                # images are never decompressed.
                with outer.open(entry.member) as fh, zipfile.ZipFile(fh) as inner:
                    xml = _read_document_xml(inner)
                if xml is None:
                    yield {**stub, "error": "no document XML in archive"}
                    continue
                record = parse_ep_xml(xml)
            except Exception as exc:  # noqa: BLE001 - keep going, report later
                log.warning("failed to parse %s: %s", entry.member, exc)
                yield {**stub, "error": f"{type(exc).__name__}: {exc}"}
                continue
            yield {**stub, **record}
