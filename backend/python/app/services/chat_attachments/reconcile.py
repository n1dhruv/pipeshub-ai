"""Discover old attachment storage that no record or upload marker can name."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from app.config.constants.arangodb import CollectionNames
from app.core.org_context import for_org
from app.services.chat_attachments.abandoned import NodeCarriedLookup
from app.services.graph_db.common.record_visibility import RecordVisibility
from app.services.janitor.task import BatchResult, JanitorContext
from app.services.storage_documents import StorageDocuments

if TYPE_CHECKING:
    from app.modules.transformers.blob_storage import BlobStorage
    from app.services.chat_attachments.abandoned import CarriedLookup
    from app.services.graph_db.interface.graph_db_provider import IGraphDBProvider
    from app.services.storage_documents import ConnectorDocument

_RECORDS = CollectionNames.RECORDS.value
_MAPPINGS = CollectionNames.VIRTUAL_RECORD_TO_DOC_ID_MAPPING.value
_PAGE = 25
_AGE = "abandonedUploadHours"
_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}"


def _identity(
    org: str, path: str | None, name: str | None, tags: dict[str, str],
) -> tuple[str, str] | None:
    root = f"{org}/PipesHub/"
    if not path or not path.startswith(root):
        return None
    relative = path[len(root):]
    raw = re.fullmatch(rf"attachments/({_UUID})", relative)
    if raw:
        return "raw", raw[1]
    parsed = re.fullmatch(rf"(?:record|metadata)_({_UUID})", name or "")
    if not parsed:
        return None
    vrid = parsed[1]
    connector = f"attachments_{org}"
    folder = f"records/{connector}"
    if relative == folder or relative.startswith(f"{folder}/") or (
        relative == f"records/{vrid}" and tags.get("connectorId") == connector
    ):
        return "parsed", vrid
    return None


async def _has_holder(graph: IGraphDBProvider, vrid: str) -> bool:
    return bool(await graph.get_records_by_virtual_record_id(
        vrid, raise_on_error=True, visibility=RecordVisibility.ALL,
    ))


def _mapping_snapshot(mapping: dict[str, Any]) -> dict[str, Any]:
    return {field: mapping.get(field) for field in ("orgId", "connectorId", "documentId", "switchSeq", "lastSwitchAt")}


class ChatAttachmentReconciliationTask:
    name = "chatAttachmentReconciliation"
    interval_seconds = 3600.0
    leased = True
    default_enabled = True
    default_dry_run = True
    setting_keys = (_AGE,)

    def __init__(
        self, *, storage: StorageDocuments | None = None, blobs: BlobStorage | None = None,
        carried: CarriedLookup | None = None,
    ) -> None:
        self._storage = storage
        self._blobs = blobs
        self._carried = carried

    async def run_batch(self, ctx: JanitorContext) -> BatchResult:
        graph = ctx.graph_provider
        if graph is None:
            return BatchResult(cursor={})
        orgs = sorted({
            str(key)
            for row in await graph.get_all_orgs(active=False, raise_on_error=True)
            if (key := row.get("_key") or row.get("id"))
        })
        resume = ctx.cursor.get("org", "")
        org = next((key for key in orgs if key >= resume), None)
        if org is None:
            return BatchResult(cursor={})

        connector = f"attachments_{org}"
        after = ctx.cursor.get("after") if org == resume else None
        mappings = org == resume and ctx.cursor.get("mappings") is True
        cutoff = ctx.now_ms - ctx.settings.age_ms(_AGE)
        storage = self._storage or StorageDocuments(ctx.raw_config_service, ctx.logger)
        blobs = self._blobs
        if blobs is None:
            from app.modules.transformers.blob_storage import BlobStorage

            blobs = BlobStorage(ctx.logger, ctx.raw_config_service, graph)
        result = BatchResult()
        with for_org(org, job=f"janitor.{self.name}"):
            if mappings:
                # shortcut: legacy mappings with neither a source tag nor a surviving document lack provenance;
                # sweep them only if a safe way to identify their source is added.
                rows = await graph.get_documents_paginated(
                    _MAPPINGS, filters={"orgId": org, "connectorId": connector},
                    sort_field="_key", limit=_PAGE, after_key=after, raise_on_error=True,
                )
                for row in rows:
                    vrid = str(row.get("_key") or row["id"])
                    result.processed += 1
                    try:
                        result.deleted += await self._mapping(ctx, graph, storage, org, cutoff, vrid, row)
                    except Exception as exc:
                        result.failed += 1
                        ctx.logger.warning("%s: mapping cleanup deferred (%s)", self.name, type(exc).__name__)
                after = (rows[-1].get("_key") or rows[-1]["id"]) if len(rows) == _PAGE else None
            else:
                docs, after = await storage.page_connector_documents(org, connector, path=None, after=after, limit=_PAGE)
                for doc in docs:
                    result.processed += 1
                    try:
                        result.deleted += await self._document(ctx, graph, storage, blobs, org, cutoff, doc)
                    except Exception as exc:
                        result.failed += 1
                        ctx.logger.warning("%s: document cleanup deferred (%s)", self.name, type(exc).__name__)

        if after or not mappings:
            result.cursor = {"org": org, "mappings": mappings or after is None, "after": after}
        else:
            next_org = next((key for key in orgs if key > org), None)
            result.cursor = {"org": next_org} if next_org else {}
        result.more = bool(result.cursor)
        return result

    async def _document(
        self, ctx: JanitorContext, graph: IGraphDBProvider, storage: StorageDocuments,
        blobs: BlobStorage, org: str, cutoff: int, doc: ConnectorDocument,
    ) -> int:
        identity = _identity(org, doc.document_path, doc.document_name, doc.tags)
        if identity is None or doc.created_at is None or doc.created_at > cutoff:
            return 0
        info = (await storage.info_many(org, [doc.document_id])).get(doc.document_id)
        if info is None or _identity(org, info.document_path, doc.document_name, info.tags) != identity:
            return 0
        kind, key = identity
        if kind == "raw":
            if await graph.get_document(key, _RECORDS, raise_on_error=True) is not None:
                return 0
            carried = self._carried or NodeCarriedLookup(ctx.raw_config_service)
            if await carried(org, [key]):
                return 0
        elif await _has_holder(graph, key):
            return 0
        if await graph.get_nodes_by_field_in(_RECORDS, "externalRecordId", [doc.document_id], raise_on_error=True):
            return 0
        if ctx.dry_run:
            return 1
        if kind == "parsed":
            mapping = await graph.get_document(key, _MAPPINGS, raise_on_error=True)
            # Preserve proof of origin if deletion succeeds and this process exits before the mapping page.
            if (
                mapping
                and mapping.get("orgId") == org
                and mapping.get("documentId") == doc.document_id
                and mapping.get("connectorId") is None
                and not await graph.update_node_fields_if_match(
                    key, _MAPPINGS, {"connectorId": f"attachments_{org}"}, _mapping_snapshot(mapping),
                )
            ):
                return 0
            if await _has_holder(graph, key):
                return 0
        return await blobs.purge_document(org, doc.document_id)

    @staticmethod
    async def _mapping(
        ctx: JanitorContext, graph: IGraphDBProvider, storage: StorageDocuments,
        org: str, cutoff: int, vrid: str, row: dict[str, Any],
    ) -> int:
        switched_at = row.get("lastSwitchAt")
        if (row.get("orgId") != org or row.get("connectorId") != f"attachments_{org}"
                or not re.fullmatch(_UUID, vrid) or not isinstance(switched_at, int) or not 0 < switched_at <= cutoff):
            return 0
        document_id = row.get("documentId")
        if document_id and (await storage.info_many(org, [document_id])).get(document_id) is not None:
            return 0
        if await _has_holder(graph, vrid):
            return 0
        if ctx.dry_run:
            return 1
        return int(await graph.delete_node_if_match(vrid, _MAPPINGS, _mapping_snapshot(row)))
