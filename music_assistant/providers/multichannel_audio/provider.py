"""Multichannel Audio player provider for Music Assistant."""

from __future__ import annotations

import ctypes
import logging
from contextlib import suppress
from typing import TYPE_CHECKING

from music_assistant_models.errors import SetupFailedError

from music_assistant.models.player_provider import PlayerProvider

from .constants import (
    CHANNEL_MAP_FLAC,
    CONF_CHANNEL_MAP,
    CONF_CUSTOM_CHANNEL_MAP,
    CONF_MULTICHANNEL_LAYOUT,
    CONF_PA_SINK_NAME,
    MULTICHANNEL_CHANNELS,
    MULTICHANNEL_LAYOUT_51,
    PAIR_INDICES_BY_MAP,
    PAIR_SINK_CONF_KEYS,
)
from .pa_simple import enumerate_pa_sinks
from .player import MultiChannelPlayer, get_player_uuid

if TYPE_CHECKING:
    from music_assistant_models.config_entries import ConfigEntry


LOGGER = logging.getLogger(__name__)

_PAIR_SUFFIXES_51 = {"_front_stereo", "_center_sub", "_rear_stereo"}
_PAIR_SUFFIXES_71 = _PAIR_SUFFIXES_51 | {"_side_stereo"}


def _derive_card_name(sink_name: str, layout: str) -> str | None:
    """
    Auto-detect the stereo pair sink prefix by scanning PulseAudio remap sinks.

    For each candidate prefix, checks whether the remap sinks' master sink
    matches the configured surround sink name — giving an exact match rather
    than a string similarity heuristic.

    PipeWire note: PipeWire reports driver="PipeWire" for all sinks, not the
    module name. The ``is_remap`` detection in pa_simple.py uses
    ``node.group.startswith("remap-sink-")`` as an additional condition to
    correctly identify remap sinks on PipeWire-backed systems.

    :param sink_name: The configured surround sink name.
    :param layout: Layout string '5.1' or '7.1'.
    :returns: The detected prefix string, or None if no match found.
    """
    import json  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    required = _PAIR_SUFFIXES_71 if layout == "7.1" else _PAIR_SUFFIXES_51
    try:
        sinks = enumerate_pa_sinks()
    except Exception as err:  # noqa: BLE001 - auto-detection is best effort
        LOGGER.debug("Could not enumerate PulseAudio sinks: %s", err)
        return None

    remap_names = {s["pa_sink_name"] for s in sinks if s.get("is_remap")}

    # Build candidate prefixes from remap sink names.
    candidates: dict[str, set[str]] = {}
    for name in remap_names:
        for suffix in required:
            if name.endswith(suffix):
                prefix = name[: -len(suffix)]
                candidates.setdefault(prefix, set()).add(suffix)

    matches = [p for p, found in candidates.items() if required.issubset(found)]
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]

    # Multiple candidates — look up master sink for each via pactl to find
    # the one whose remap sinks point at our configured surround sink.
    try:
        result = subprocess.run(
            ["pactl", "--format=json", "list", "modules"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            for mod in json.loads(result.stdout):
                arg = mod.get("argument", "") or ""
                if f"master={sink_name}" in arg:
                    for prefix in matches:
                        if any(
                            f"sink_name={prefix}{suffix.lstrip('_')}" in arg
                            or f"sink_name={prefix}{suffix}" in arg
                            for suffix in required
                        ):
                            return prefix
    except Exception as err:  # noqa: BLE001 - auto-detection is best effort
        LOGGER.debug("Could not list PulseAudio modules: %s", err)

    # Fallback: prefer shorter prefix (less likely to be a generic name).
    return min(matches, key=len)


class MultiChannelAudioProvider(PlayerProvider):
    """Player provider that streams multichannel audio via stereo PA remap sink pairs."""

    _player: MultiChannelPlayer | None

    async def get_config_entries(self) -> tuple[ConfigEntry, ...]:
        """Return the (options) config entries for this provider instance."""
        from . import get_config_entries  # noqa: PLC0415

        return await get_config_entries(self.mass, self.instance_id)

    async def handle_async_init(self) -> None:
        """Handle async initialization of the provider."""
        try:
            ctypes.CDLL("libpulse-simple.so.0")
        except OSError as err:
            msg = (
                "PulseAudio client library (libpulse-simple.so.0) not found: "
                "this provider needs a server with PulseAudio access"
            )
            raise SetupFailedError(msg) from err
        self._player = None

    async def loaded_in_mass(self) -> None:
        """Handle provider fully loaded in Music Assistant."""
        await self._register_player()

    async def unload(self, is_removed: bool = False) -> None:
        """Handle unload/removal of the provider."""
        if self._player:
            with suppress(Exception):
                await self._player.stop_stream()
            with suppress(Exception):
                await self.mass.players.unregister(self._player.protocol_id)
            self._player = None

    async def cmd_volume_set(self, player_id: str, volume_level: int) -> None:
        """Set volume level (0-100) for the player."""
        if self._player and self._player.protocol_id == player_id:
            await self._player.volume_set(volume_level)

    async def cmd_volume_mute(self, player_id: str, muted: bool) -> None:
        """Mute/unmute the player."""
        if self._player and self._player.protocol_id == player_id:
            await self._player.volume_mute(muted)

    async def cmd_stop(self, player_id: str) -> None:
        """Send stop command to the player."""
        if self._player and self._player.protocol_id == player_id:
            await self._player.stop_stream()

    async def _register_player(self) -> None:
        """Register a single multichannel player from provider configuration."""
        sink_name = str(self.config.get_value(CONF_PA_SINK_NAME) or "")
        if not sink_name:
            self.logger.warning("No PA sink configured — skipping player registration")
            return

        layout = str(self.config.get_value(CONF_MULTICHANNEL_LAYOUT) or MULTICHANNEL_LAYOUT_51)
        channels = MULTICHANNEL_CHANNELS[layout]
        channel_map = str(self.config.get_value(CONF_CHANNEL_MAP) or "flac")
        custom_map = str(self.config.get_value(CONF_CUSTOM_CHANNEL_MAP) or "")

        # Query native format from the surround sink via pactl.
        sample_rate, bit_depth, _ = await self.mass.loop.run_in_executor(
            None, _query_sink_format, sink_name
        )

        # Explicitly configured pair sinks win; only when every pair the layout needs is
        # set do we skip auto-detection, so a half-filled form keeps the old behaviour.
        needed_pairs = PAIR_INDICES_BY_MAP[CHANNEL_MAP_FLAC][layout]
        pair_sink_names = {
            pair: str(self.config.get_value(PAIR_SINK_CONF_KEYS[pair]) or "")
            for pair in needed_pairs
        }
        card_name: str | None
        if all(pair_sink_names.values()):
            card_name = "configured"
            self.logger.info("Using configured pair sinks: %s", pair_sink_names)
            # Instances can share a surround sink with other pair sinks, so the ID
            # includes them; with auto-detected pairs it stays the one from the sink.
            player_id = get_player_uuid("|".join([sink_name, *pair_sink_names.values()]))
        else:
            player_id = get_player_uuid(sink_name)
            pair_sink_names = {}
            # Auto-detect the stereo pair sink prefix from PA remap sinks.
            card_name = await self.mass.loop.run_in_executor(
                None, _derive_card_name, sink_name, layout
            )
        if not card_name:
            self.logger.error(
                "Could not auto-detect stereo pair sink prefix for layout %s — "
                "no matching remap sinks found via pactl. "
                "Ensure the Stereo Pairs addon is running and has created remap sinks.",
                layout,
            )
            return
        self.logger.info("Auto-detected stereo pair sink prefix: %s", card_name)

        if self.mass.players.get_protocol(player_id):
            self.logger.error(
                "Another Multichannel Audio instance already has a player for sink %s "
                "with these pair sinks — skipping player registration",
                sink_name,
            )
            return

        self._player = MultiChannelPlayer(
            provider=self,
            player_id=player_id,
            card_name=card_name,
            display_name=self.config.name or f"Multichannel Audio ({layout})",
            channels=channels,
            layout=layout,
            sample_rate=sample_rate,
            bit_depth=bit_depth,
            channel_map=channel_map,
            custom_channel_map=custom_map,
            pair_sink_names=pair_sink_names,
        )
        await self._player.restore_state()
        await self._player.apply_restored_volume()
        await self.mass.players.register(self._player)

        self.logger.info(
            "Registered multichannel player: %s (%s, %dch, %dHz, %dbit) -> pairs: %s",
            sink_name,
            layout,
            channels,
            sample_rate,
            bit_depth,
            list(self._player._pair_sinks.keys()),
        )


def _query_sink_format(sink_name: str) -> tuple[int, int, int]:
    """
    Query native sample rate, bit depth, and channel count for a PA sink via pactl.

    :param sink_name: The PulseAudio sink name.
    :returns: Tuple of (sample_rate, bit_depth, channels). Falls back to (48000, 16, 0).
    """
    import json  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    try:
        result = subprocess.run(
            ["pactl", "--format=json", "list", "sinks"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            for sink in json.loads(result.stdout):
                if sink.get("name") == sink_name:
                    spec_str: str = sink.get("sample_specification", "")
                    parts = spec_str.split()
                    fmt = parts[0]
                    channels = int(parts[1].replace("ch", ""))
                    sample_rate = int(parts[2].replace("Hz", ""))
                    bit_depth = int("".join(filter(str.isdigit, fmt.split("le")[0].split("be")[0])))
                    return sample_rate, bit_depth, channels
    except Exception as err:  # noqa: BLE001 - fall back to defaults below
        LOGGER.debug("Could not read format of sink %s: %s", sink_name, err)
    return 48000, 16, 0
