"""Start a new run in the real game from its menus, through the mod.

Main menu → single player → standard → the character → embark. The game sometimes keeps single
player closed until an unlock of the timeline (年代記) has been looked at. With a mod that knows
``timeline_reveal`` (see headless_patches/), ``start_run`` opens the timeline, clicks the waiting
epochs as a player would and goes on; with an older mod it says why it stopped.
"""
from __future__ import annotations

import time

# Popups and tutorials the game can show on the way: the harmless answer for each.
_ANSWERS = {"tutorial_prompt": "no", "tutorial": "advance"}


def _options(state: dict) -> list[str]:
    return [o if isinstance(o, str) else o.get("name") for o in state.get("options") or []
            if isinstance(o, str) or o.get("enabled", True)]


def start_run(bridge, character: str = "IRONCLAD", timeout: float = 90.0, log=print) -> str:
    """Returns "started", or why the run could not be started."""
    end = time.monotonic() + timeout
    last = None
    revealing = False  # in the timeline to reveal epochs
    revealed = False  # nothing left to reveal there
    while time.monotonic() < end:
        state = bridge._request("GET")
        kind, screen = state.get("state_type"), state.get("menu_screen")
        options = _options(state)
        if kind not in ("menu", "game_over"):
            return "started"
        if kind == "game_over":
            choice = "main_menu"
        elif screen == "main":
            if "singleplayer" not in options:
                pending = [o for o in state.get("blocked_options") or []
                           if o.get("reason") == "manual_epoch_reveal_required"]
                if revealing:  # been there and it did not help
                    return "singleplayer_unavailable_after_timeline"
                if not pending and "timeline" not in options:
                    return "singleplayer_unavailable"
                revealing = True
                choice = "timeline_reveal" if pending else "timeline"
            else:
                choice = "singleplayer"
        elif screen == "singleplayer":
            choice = "standard"
        elif screen == "character_select":
            chosen = (state.get("selected_character") or "").upper()
            if last == "embark":  # the run is being set up
                time.sleep(1.0)
                continue
            choice = "embark" if chosen == character or last == character else character
        elif screen in _ANSWERS:
            choice = _ANSWERS[screen]
        elif screen == "timeline":
            # Reveal a waiting epoch, go through the screens it opens, repeat; then back.
            if not revealing or revealed:
                choice = "back"
            elif last in ("reveal", "advance"):
                choice = "advance"
            else:
                choice = "reveal"
        else:
            choice = None
        if choice is None:
            log(f"[自動開始] 知らない画面です: {screen} {options}")
            time.sleep(2.0)
            continue
        r = bridge.menu_select(choice)
        if choice == "timeline_reveal" and r.get("status") != "ok":
            return "timeline_unlock_pending"  # this mod cannot do it
        if choice == "reveal" and r.get("done"):
            revealed = True
        if choice == "advance" and (r.get("done") or r.get("status") != "ok"):
            choice = "advance_done"
        log(f"[自動開始] {screen or kind}: {choice} → {r.get('status')} {r.get('message') or r.get('error') or ''}"[:200])
        last = choice
        time.sleep(1.5 if r.get("status") == "ok" else 3.0)
    return "timeout"
