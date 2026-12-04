from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.config.constants.arangodb import CollectionNames
from app.core.org_context import current_org_id
from app.services.chat_attachments.reconcile import ChatAttachmentReconciliationTask
from app.services.graph_db.common.record_visibility import RecordVisibility
from app.services.storage_documents import ConnectorDocument

ORG = "org"
RECORD = "00000000-0000-4000-8000-000000000001"
VRID = "00000000-0000-4000-8000-000000000002"
RAW = ConnectorDocument("raw", "report", f"{ORG}/PipesHub/attachments/{RECORD}", 10)
PARSED = ConnectorDocument("parsed", f"record_{VRID}", f"{ORG}/PipesHub/records/attachments_{ORG}/report", 10)
MAPPING = CollectionNames.VIRTUAL_RECORD_TO_DOC_ID_MAPPING.value


@pytest.fixture
def sweep() -> SimpleNamespace:
    graph = SimpleNamespace(
        get_all_orgs=AsyncMock(return_value=[{"id": ORG}]),
        get_document=AsyncMock(return_value=None),
        get_nodes_by_field_in=AsyncMock(return_value=[]),
        get_records_by_virtual_record_id=AsyncMock(return_value=[]),
        get_documents_paginated=AsyncMock(return_value=[]),
        update_node_fields_if_match=AsyncMock(return_value=True),
        delete_node_if_match=AsyncMock(return_value=True),
    )
    store = {doc.document_id: doc for doc in (RAW, PARSED)}

    async def page(org_id: str, connector: str, *, path: str | None, after: str | None, limit: int) -> tuple[list[ConnectorDocument], None]:
        assert org_id == current_org_id() == ORG
        assert connector == f"attachments_{ORG}"
        assert path is None and after is None and limit > 0
        return list(store.values()), None

    async def info(org_id: str, ids: list[str]) -> dict[str, ConnectorDocument | None]:
        assert org_id == ORG
        return {key: store.get(key) for key in ids}

    async def purge(org_id: str, key: str) -> int:
        assert org_id == ORG
        return int(store.pop(key, None) is not None)

    storage = SimpleNamespace(page_connector_documents=AsyncMock(side_effect=page), info_many=AsyncMock(side_effect=info))
    blobs = SimpleNamespace(purge_document=AsyncMock(side_effect=purge))
    carried = AsyncMock(return_value=set())
    task = ChatAttachmentReconciliationTask(storage=storage, blobs=blobs, carried=carried)
    ctx = SimpleNamespace(
        graph_provider=graph, cursor={}, now_ms=100, settings=SimpleNamespace(age_ms=lambda _: 20),
        dry_run=False, raw_config_service=None, logger=MagicMock(),
    )
    return SimpleNamespace(
        graph=graph, store=store, storage=storage, blobs=blobs, carried=carried, task=task, ctx=ctx,
    )


@pytest.mark.asyncio
async def test_finds_original_file_without_the_id_in_a_marker(sweep: SimpleNamespace) -> None:
    sweep.store.pop("parsed")
    result = await sweep.task.run_batch(sweep.ctx)
    assert result.deleted == 1
    assert not sweep.store
    sweep.blobs.purge_document.assert_awaited_once_with(ORG, "raw")
    assert (await sweep.task.run_batch(sweep.ctx)).deleted == 0


@pytest.mark.asyncio
async def test_late_commit_and_retry_keep_enough_information_to_delete_the_mapping(sweep: SimpleNamespace) -> None:
    sweep.store.clear()
    initial = await sweep.task.run_batch(sweep.ctx)
    assert initial.deleted == 0
    sweep.ctx.cursor = initial.cursor
    assert not (await sweep.task.run_batch(sweep.ctx)).more
    sweep.ctx.cursor = {}

    legacy = {"id": VRID, "orgId": ORG, "documentId": "parsed", "switchSeq": 1, "lastSwitchAt": 10}
    sweep.store["parsed"] = PARSED
    sweep.graph.get_document.return_value = legacy
    sweep.blobs.purge_document.side_effect = ConnectionError
    failed = await sweep.task.run_batch(sweep.ctx)
    assert failed.failed == 1 and failed.deleted == 0
    sweep.graph.update_node_fields_if_match.assert_awaited_once()

    tagged = {**legacy, "connectorId": f"attachments_{ORG}"}
    sweep.graph.get_document.return_value = tagged
    sweep.graph.get_documents_paginated.return_value = [tagged]
    sweep.blobs.purge_document.side_effect = lambda _org, key: int(sweep.store.pop(key) is not None)
    documents = await sweep.task.run_batch(sweep.ctx)
    assert documents.deleted == 1
    sweep.ctx.cursor = documents.cursor
    mappings = await sweep.task.run_batch(sweep.ctx)
    assert mappings.deleted == 1 and not mappings.more
    sweep.graph.delete_node_if_match.assert_awaited_once_with(
        VRID, MAPPING, {k: v for k, v in tagged.items() if k != "id"},
    )


@pytest.mark.asyncio
async def test_dry_run_reports_candidates_and_resumes_from_storage_cursor(sweep: SimpleNamespace) -> None:
    sweep.ctx.dry_run = sweep.task.default_dry_run
    sweep.storage.page_connector_documents.side_effect = [([RAW], "raw"), ([PARSED], None)]
    first = await sweep.task.run_batch(sweep.ctx)
    sweep.ctx.cursor = first.cursor
    second = await sweep.task.run_batch(sweep.ctx)
    assert first.deleted == second.deleted == 1
    assert second.cursor["mappings"] is True
    assert sweep.storage.page_connector_documents.call_args.kwargs["after"] == "raw"
    sweep.blobs.purge_document.assert_not_awaited()
    sweep.graph.update_node_fields_if_match.assert_not_awaited()


@pytest.mark.asyncio
async def test_keeps_carried_shared_and_out_of_scope_documents(sweep: SimpleNamespace) -> None:
    sweep.carried.return_value = {RECORD}
    sweep.graph.get_records_by_virtual_record_id.return_value = ["another-record"]
    sweep.store["harness"] = ConnectorDocument("harness", "file", f"{ORG}/PipesHub/attachments/agent-harness-object-x", 10)
    sweep.store["other"] = ConnectorDocument("other", RAW.document_name, RAW.document_path.replace(ORG, "other", 1), 10)
    result = await sweep.task.run_batch(sweep.ctx)
    assert result.processed == 4 and result.deleted == 0
    sweep.graph.get_records_by_virtual_record_id.assert_awaited_once_with(
        VRID, raise_on_error=True, visibility=RecordVisibility.ALL,
    )
    sweep.blobs.purge_document.assert_not_awaited()


@pytest.mark.asyncio
async def test_unavailable_reference_checks_erase_nothing(sweep: SimpleNamespace) -> None:
    sweep.graph.get_document.side_effect = ConnectionError
    sweep.graph.get_records_by_virtual_record_id.side_effect = ConnectionError
    result = await sweep.task.run_batch(sweep.ctx)
    assert result.failed == 2 and result.deleted == 0
    sweep.blobs.purge_document.assert_not_awaited()


@pytest.mark.asyncio
async def test_mapping_without_a_file_is_detected_and_a_concurrent_switch_is_kept(sweep: SimpleNamespace) -> None:
    sweep.ctx.cursor = {"org": ORG, "mappings": True}
    sweep.store.clear()
    mapping = {
        "id": VRID, "orgId": ORG, "connectorId": f"attachments_{ORG}",
        "documentId": "gone", "switchSeq": 1, "lastSwitchAt": 10,
    }
    sweep.graph.get_documents_paginated.return_value = [mapping]
    sweep.ctx.dry_run = True
    assert (await sweep.task.run_batch(sweep.ctx)).deleted == 1
    sweep.graph.delete_node_if_match.assert_not_awaited()

    sweep.ctx.dry_run = False
    sweep.graph.delete_node_if_match.return_value = False
    assert (await sweep.task.run_batch(sweep.ctx)).deleted == 0
    assert sweep.graph.delete_node_if_match.call_args.args[2]["switchSeq"] == 1


@pytest.mark.asyncio
async def test_a_new_upload_has_time_to_finish(sweep: SimpleNamespace) -> None:
    sweep.ctx.now_ms = 25
    assert (await sweep.task.run_batch(sweep.ctx)).deleted == 0
    sweep.graph.get_document.assert_not_awaited()
    sweep.blobs.purge_document.assert_not_awaited()
