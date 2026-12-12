"""Sender capability through real native admission, SQLite claim, reconstruction and plugin hooks.

Only SDK/name lookups and the inference body are replaced. Policy, session routing, compression,
claim fences, plugin discovery and gateway context binding execute their real implementations.
"""

import asyncio
import contextvars
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, PlatformConfig
from gateway.run import GatewayRunner
from gateway.session import build_session_context
from gateway.session_authority import SessionAuthority, admission_row, initialize_session_authority

from gateway.session_ingress import execute_admission
from gateway.session_ingress_context import native_callback, register_transport_home
from hermes_cli.plugin_session import admitted_turn_sender
from hermes_cli.plugins import PluginManager
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.core.identity import SessionId
from persistence_assembly import close_stores_under
from tests.gateway.session_claims import claim
from tests.hermes_cli.plugin_host_support import _home_with_plugins


PLUGIN = '''
from hermes_cli import plugin_session


def register(ctx):
    ctx.register_hook("post_llm_call", lambda **kw: [
        plugin_session.admitted_turn_sender(), ctx.admitted_turn_sender()])
'''


async def _slack_event(adapter, kind, monkeypatch):
    for name, result in (("_resolve_user_name", "Sender"), ("_resolve_channel_name", "Chat"),
                         ("_resolve_user_is_bot", False)):
        monkeypatch.setattr(adapter, name, AsyncMock(return_value=result))
    return await adapter._build_message_event(
        {"channel_type": kind}, text="connect", original_text="connect", command_probe_text="connect",
        is_command_text=False, channel_id="D123" if kind == "im" else "G123", team_id="W123",
        ts="123.456", user_id="sender-42", thread_ts=None, is_dm=kind in {"im", "mpim"},
        media_urls=[], media_types=[], media_text_inlined=[], channel_context=None)


async def _teams_event(adapter, kind, monkeypatch):
    received = AsyncMock()
    monkeypatch.setattr(adapter, "handle_message", received)
    activity = SimpleNamespace(
        id="activity-1", text="connect", attachments=[],
        from_=SimpleNamespace(id="sender-42", aad_object_id="sender-42", name="Sender"),
        conversation=SimpleNamespace(id="teams-chat", conversation_type=kind, tenant_id="tenant-1"))
    await adapter._on_message(SimpleNamespace(activity=activity, conversation_ref="reference"))
    return received.call_args.args[0]


async def _rig(tmp_path, monkeypatch, platform="slack", kind=None, isolation="in_process"):
    from gateway import run as gateway_run

    home = _home_with_plugins(tmp_path, monkeypatch, {"senderprobe": PLUGIN}, isolation=isolation)
    monkeypatch.setenv(platform.upper() + "_ALLOWED_USERS", "sender-42")
    (home / ".env").write_text(platform.upper() + "_ALLOWED_USERS=sender-42\n", encoding="utf-8")
    from gateway.platform_registry import PlatformEntry, platform_registry
    registration = SimpleNamespace(register_platform=lambda **kwargs: platform_registry.register(PlatformEntry(**kwargs)))
    config = PlatformConfig(enabled=True, extra={"require_mention": False})
    if platform == "slack":
        from tests.gateway.test_slack import SlackAdapter
        from plugins.platforms.slack.adapter import register
        register(registration)
        adapter = SlackAdapter(config)
        event = await _slack_event(adapter, kind or "im", monkeypatch)
    else:
        from tests.gateway.test_teams import TeamsAdapter, register
        register(registration)
        adapter = TeamsAdapter(config)
        event = await _teams_event(adapter, kind, monkeypatch)
    runner = GatewayRunner(GatewayConfig(sessions_dir=home / "sessions", multiplex_profiles=False))
    runner.adapters = {adapter.platform: adapter}
    monkeypatch.setattr(gateway_run, "_gateway_runner_ref", lambda: runner)
    # Hold the automatic drain; each test explicitly commits a real claim before execution.
    monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)
    authority = await initialize_session_authority(runner, profile_id=str(home), instance_id="sender-test")
    register_transport_home(runner, None, home)
    manager = PluginManager()
    manager.discover_and_load()
    assert manager._plugins["senderprobe"].error is None
    return SimpleNamespace(home=home, runner=runner, authority=authority, adapter=adapter,
                           event=event, manager=manager, monkeypatch=monkeypatch)


async def _execute(rig, inspect=None, *, compressed=False):
    authority, runner = rig.authority, rig.runner
    ref = authority.register(rig.event.source)
    if compressed:
        authority.persistence.lineage.publish_compression_child(
            ref.session_id, CompressionChild(session_id=SessionId("compressed-tip"), source=rig.adapter.platform.value),
            [NewMessage.from_live({"role": "user", "content": "earlier conversation"})], require_compression_lease=False)
        route = authority.sessions[ref.session_id].route
        assert runner.session_store.advance_compression_session(route, ref.session_id, "compressed-tip")
    with native_callback(runner, rig.event, rig.home):
        await authority.admit_native(rig.event)
    record = authority.persistence.admissions.list(session_id=ref.session_id)[0]
    row = claim(authority, ref, admission_row(record))
    observations = []

    async def inference(event):
        assert event is not rig.event  # the normal durable reconstruction, not the admission object
        assert event._gateway_accepted is False  # trust is NOT deserialized onto the event
        entry = runner.session_store.get_or_create_session(event.source)
        context = build_session_context(event.source, runner.config, entry, event)
        with runner._session_env_scope(context):
            observations.append(await asyncio.to_thread(rig.manager.invoke_hook, "post_llm_call"))
            if inspect:
                inspect(event, ref, row)


    rig.monkeypatch.setattr(runner, "_handle_message", inference)
    await execute_admission(authority, ref, row)
    return observations[0][0], ref, row


def _close(rig):
    rig.manager.unload()
    host = getattr(rig.manager, "_plugin_host_instance", None)
    if host is not None:
        host.shutdown()
    close_stores_under(rig.authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize("platform,kind", [("slack", "im"), ("teams", "personal")])
@pytest.mark.parametrize("compressed", [False, True])
async def test_claimed_native_turn_reaches_plugin_after_reconstruction(tmp_path, monkeypatch, platform, kind, compressed):
    rig = await _rig(tmp_path, monkeypatch, platform, kind)
    copied = []

    def inspect(_event, ref, _row):
        from gateway.session_context import scoped_current_session_id
        copied.append(contextvars.copy_context())
        if compressed:
            with scoped_current_session_id(ref.session_id):
                assert admitted_turn_sender() is None  # right root, obsolete physical transcript

    try:
        results, ref, row = await _execute(rig, inspect, compressed=compressed)
        direct, via_ctx = results
        assert direct == via_ctx
        assert via_ctx["sender_id"] == "sender-42"
        assert via_ctx["one_to_one"] is True
        assert via_ctx["owner_session_id"] == ref.session_id
        assert via_ctx["session_id"] == ("compressed-tip" if compressed else ref.session_id)
        assert via_ctx["admission_id"] == row["admission_id"]
        assert via_ctx["claim_fence"] == {"epoch": row["owner_epoch"], "generation": row["generation"]}
        # Even a context copied while live loses its receipt when execution unwinds.
        assert copied[0].run(admitted_turn_sender) is None
        assert admitted_turn_sender() is None
    finally:
        _close(rig)


@pytest.mark.asyncio
@pytest.mark.parametrize("platform,kind", [("slack", "mpim"), ("slack", "channel"), ("teams", None),
                                           ("teams", "unrecognized"), ("teams", "groupChat")])
async def test_private_consumer_gate_rejects_non_one_to_one_audiences(tmp_path, monkeypatch, platform, kind):
    rig = await _rig(tmp_path, monkeypatch, platform, kind)
    try:
        results, _, _ = await _execute(rig)
        assert results[1] is not None  # admitted sender is informational for group consumers too
        assert results[1]["one_to_one"] is False
    finally:
        _close(rig)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["platform", "chat_id", "chat_type", "thread_id", "user_id", "user_id_alt",
                                   "scope_id", "parent_chat_id", "profile", "session_id", "session_key", "actor_id"])
async def test_claim_refuses_mixed_bound_identity(tmp_path, monkeypatch, field):
    from gateway.session_context import _VAR_MAP

    rig = await _rig(tmp_path, monkeypatch)
    def inspect(*_):
        var = _VAR_MAP["HERMES_SESSION_" + ("ID" if field == "session_id" else "KEY" if field == "session_key" else field.upper())]
        token = var.set("other")
        try:
            assert admitted_turn_sender() is None
        finally:
            var.reset(token)
    try:
        await _execute(rig, inspect)
    finally:
        _close(rig)


@pytest.mark.asyncio
async def test_claim_refuses_replaced_event_steer_and_stale_fence(tmp_path, monkeypatch):
    from gateway.session_context import _SESSION_TURN_EVENT
    from hermes_scope import TurnScope, current_scope, push_state

    rig = await _rig(tmp_path, monkeypatch)
    def inspect(event, _ref, _row):
        forged = replace(event)
        forged._gateway_accepted = True
        token = _SESSION_TURN_EVENT.set(forged)
        try:
            assert admitted_turn_sender() is None
        finally:
            _SESSION_TURN_EVENT.reset(token)
        scope = current_scope()
        assert isinstance(scope, TurnScope)
        with push_state(scope=replace(scope, fence=replace(scope.fence, generation=scope.fence.generation + 1))):
            assert admitted_turn_sender() is None
        event.user_id = ""  # the real mixed-sender steer signal
        assert admitted_turn_sender() is None
    try:
        await _execute(rig, inspect)
    finally:
        _close(rig)


@pytest.mark.asyncio
async def test_forged_payload_receipt_does_not_authorize_without_execution(tmp_path, monkeypatch):
    from agent.runtime_scope import bind_turn, claim_fence
    from gateway.session_envelope import restore_native

    rig = await _rig(tmp_path, monkeypatch)
    try:
        with native_callback(rig.runner, rig.event, rig.home):
            await rig.authority.admit_native(rig.event)
        ref = rig.authority.register(rig.event.source)
        row = claim(rig.authority, ref, admission_row(rig.authority.persistence.admissions.list(session_id=ref.session_id)[0]))
        row["payload"]["native_text_v1"]["event"]["_gateway_accepted"] = True
        with pytest.raises(TypeError, match="_gateway_accepted"):
            restore_native(row["payload"], rig.runner)
        del row["payload"]["native_text_v1"]["event"]["_gateway_accepted"]
        forged = restore_native(row["payload"], rig.runner)
        forged._gateway_accepted = True
        entry = rig.runner.session_store.get_or_create_session(forged.source)
        context = build_session_context(forged.source, rig.runner.config, entry, forged)
        with bind_turn(ref.session_id, row["admission_id"], claim_fence(row)), rig.runner._session_env_scope(context):
            assert admitted_turn_sender() is None
    finally:
        _close(rig)


@pytest.mark.asyncio
async def test_settled_claim_cannot_be_replayed_even_inside_its_execution(tmp_path, monkeypatch):
    rig = await _rig(tmp_path, monkeypatch)

    def inspect(_event, _ref, row):
        assert admitted_turn_sender() is not None
        rig.authority.persistence.admissions.settle(
            epoch=rig.authority.epoch, admission_id=row["admission_id"], generation=row["generation"],
            outcome="completed")
        assert admitted_turn_sender() is None

    try:
        _, ref, row = await _execute(rig, inspect)
        # A stale caller replaying the old claim row gets no capability, either.
        async def replay(event):
            entry = rig.runner.session_store.get_or_create_session(event.source)
            context = build_session_context(event.source, rig.runner.config, entry, event)
            with rig.runner._session_env_scope(context):
                assert admitted_turn_sender() is None
        monkeypatch.setattr(rig.runner, "_handle_message", replay)
        await execute_admission(rig.authority, ref, row)
    finally:
        _close(rig)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["internal", "bot"])
async def test_live_claim_cannot_outlive_human_event_identity(tmp_path, monkeypatch, kind):
    rig = await _rig(tmp_path, monkeypatch)

    def inspect(event, _ref, _row):
        assert admitted_turn_sender() is not None
        if kind == "internal":
            event.internal = True
        else:
            event.source.is_bot = True
        assert admitted_turn_sender() is None

    try:
        await _execute(rig, inspect)
    finally:
        _close(rig)


@pytest.mark.asyncio
@pytest.mark.parametrize("platform,kind", [("slack", "im"), ("teams", "personal")])
async def test_transport_policy_not_routed_runtime_policy_is_rechecked(tmp_path, monkeypatch, platform, kind):
    from gateway.profile_routing import parse_profile_routes
    from gateway.run import _profile_runtime_scope
    from gateway.session_authorities import SessionAuthorities
    from hermes_cli.profile_env import invalidate_env_file_cache
    from hermes_constants import get_hermes_home

    rig = await _rig(tmp_path, monkeypatch, platform, kind)
    satellite = rig.home / "profiles" / "satellite"
    from tui_gateway.launch_profile_policy import activate_multi_profile_hosting
    activate_multi_profile_hosting()
    satellite.mkdir(parents=True)
    gate = platform.upper() + "_ALLOWED_USERS"
    (satellite / ".env").write_text(gate + "=someone-else\n", encoding="utf-8")
    (satellite / "config.yaml").write_text("{}\n", encoding="utf-8")
    runner = rig.runner
    launch_authority = rig.authority
    runner.config.multiplex_profiles = True
    runner.config._runtime_profile_homes = [("default", rig.home), ("satellite", satellite)]
    runner.config.profile_routes = parse_profile_routes([
        {"name": "routed", "platform": platform, "chat_id": rig.event.source.chat_id, "profile": "satellite"}])
    runner._profile_adapters = {"satellite": {}}
    registry = runner.session_authorities = SessionAuthorities(rig.home, multiplexed=True)
    registry.add(rig.home, launch_authority, name="default")
    with _profile_runtime_scope(satellite):
        rig.authority = await initialize_session_authority(
            runner, profile_id=str(satellite), instance_id="satellite", register=False)
    registry.add(satellite, rig.authority, name="satellite")
    rig.event.source.profile = "satellite"

    def inspect(event, _ref, _row):
        from gateway.platforms._shared import platform_gate_env
        assert get_hermes_home() == satellite
        assert platform_gate_env(gate) == "someone-else"
        assert runner._authorization_home_for_source(event.source) == rig.home
        assert runner._is_user_authorized(event.source) is False  # ambient runtime denies
        sender = admitted_turn_sender()
        assert sender is not None and sender["profile"] == "satellite"  # receiving bot permits
        # Operator removes the sender from the receiving bot, while the runtime now permits it.
        (rig.home / ".env").write_text(gate + "=someone-else\n", encoding="utf-8")
        (satellite / ".env").write_text(gate + "=sender-42\n", encoding="utf-8")
        invalidate_env_file_cache()
        assert admitted_turn_sender() is None

    try:
        with _profile_runtime_scope(satellite):
            results, _, _ = await _execute(rig, inspect)
        assert results[1]["one_to_one"] is True
    finally:
        _close(rig)
        close_stores_under(launch_authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.platforms("any")
async def test_hosted_plugin_checks_real_claimed_gateway_context(tmp_path, monkeypatch):
    rig = await _rig(tmp_path, monkeypatch, isolation="host")
    try:
        results, _, _ = await _execute(rig)
        assert results[0] is None
        assert results[1]["one_to_one"] is True
        assert await asyncio.to_thread(rig.manager.invoke_hook, "post_llm_call") == [[None, None]]
    finally:
        _close(rig)
