"""Tinder Chat metadata for the native, screenshot-protected Android inbox."""
import hashlib
import json
import re
import shlex
from pathlib import Path

from .notify import same


def active_alerts(dev):
    """Sample before opening Chat, which can clear active notifications."""
    alerts = set()
    try:
        keys = dev.shell("cmd notification list", timeout=4).splitlines()
    except Exception:
        return alerts
    for key in dict.fromkeys(k.strip() for k in keys):
        if not re.fullmatch(r"\d+\|com\.tinder\|-?\d+\|[\w.:@/-]*\|\d+(?:\|[\w.:@/-]+)?", key):
            continue
        try:
            record = dev.shell("cmd notification get " + shlex.quote(key),
                               timeout=3, allow_meta=True)
        except Exception:
            continue
        if not re.search(r"^NotificationRecord\([^\n]*\bpkg=com\.tinder\s", record.strip()):
            continue
        if "GROUP_SUMMARY" in record:
            continue
        fields = dict(re.findall(
            r"(?m)^[ \t]*android\.(title|text|bigText)=\w+[ \t]*\(([^\r\n]*)\)[ \t]*\r?$",
            record))
        title = fields.get("title", "").strip()
        for key_name in ("text", "bigText"):
            body = fields.get(key_name, "").strip()
            if body:
                alerts.add((title, body))
    return alerts


def _confirmed(alerts, name, preview):
    """Only corroborate native rows. Never forward notification text directly."""
    who = re.escape(name.strip())
    for title, body in alerts:
        if preview is None:
            if any(re.fullmatch(
                    rf"(?:(?:you(?:'ve)? (?:have )?(?:matched|got a new match)|new match) with {who}"
                    rf"|you and {who} (?:have matched|matched|are a match)|{who} and you matched)[!. ]*",
                    part, re.I) for part in (title, body)):
                return True
        elif re.fullmatch(rf"(?:(?:new )?message from )?{who}", title, re.I):
            if same(body, preview):
                return True
        elif title.casefold() in ("tinder", "new message", ""):
            match = re.fullmatch(rf"{who}:\s*(.+)", body, re.I)
            if match and same(match[1], preview):
                return True
    return False


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _children(row):
    for child in row.children:
        yield child
        yield from _children(child)


def inbox_notes(screen, directory, serial, sampled, alerts=()):
    """Mark explicit badges anywhere and compare only anchored top-of-list rows."""
    if screen.package != "com.tinder":
        return ""
    ids = {e.resource_id for e in screen.elements}
    if "matchListRecycler" not in ids or not any(
            e.resource_id == "action_matches" and e.selected for e in screen.elements):
        return ""
    notes = []
    for kind, rid, anchor in [
        ("match", "newMatchAvatarAndNameContainer", "fastMatchLikesCount"),
        ("message", "matchRowView", "matches_messages_title"),
    ]:
        rows = []
        top = anchor in {n.resource_id for n in screen.nodes}
        for row in screen.elements:
            if row.resource_id != rid:
                continue
            fields = {c.resource_id: c for c in _children(row) if c.visible}
            name = fields.get("matchName")
            preview = fields.get("message")
            if not name or not name.text or (kind == "message" and
                                             (not preview or not preview.text)):
                continue
            outgoing = "replyArrow" in fields
            badge = any(key.lower() in {
                "unreadindicator", "unreaddot", "unreadbadge", "unreadcount",
                "newmatchindicator", "newmatchdot", "unreadmessageindicator"
            } for key in fields)
            identity = [name.text, preview.text if preview else "", outgoing]
            rows.append((_digest(json.dumps(identity)), row.index, outgoing))
            if outgoing:
                notes.append(f"#{row.index} outgoing, skip")
            elif _confirmed(alerts, name.text, preview.text if preview else None):
                notes.append(f"#{row.index} Android {kind} notification")
            elif badge:
                notes.append(f"#{row.index} explicit {kind} badge")
        if not top or not rows or kind in sampled:
            continue
        path = Path(directory) / f"tinder-{_digest(serial)[:16]}-{kind}.json"
        current = [row[0] for row in rows]
        try:
            previous = json.loads(path.read_text()) if path.exists() else []
            if not isinstance(previous, list):
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(current))
            tmp.replace(path)
        except (OSError, ValueError):
            notes.append(f"{kind} comparison unavailable")
            continue
        sampled.add(kind)
        # A familiar row below a new prefix distinguishes arrivals from scrolling.
        if previous and any(key in previous for key in current):
            for key, index, outgoing in rows:
                if key in previous:
                    break
                if not outgoing and not any(n.startswith(f"#{index} ") for n in notes):
                    notes.append(f"#{index} new {kind} since previous top snapshot (unread unknown)")
    return "Tinder Chat: " + ", ".join(notes) if notes else ""
