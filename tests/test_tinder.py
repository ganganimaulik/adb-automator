from adbagent.screen import Element, Screen
from adbagent.tinder import inbox_notes


def field(key, text="", **kwargs):
    return Element(resource_id_raw="com.tinder:id/" + key, text=text, **kwargs)


def inbox(*items, top=True):
    rows = [field("action_matches", selected=True), field("matchListRecycler")]
    if top:
        rows.extend([field("matches_messages_title"), field("fastMatchLikesCount")])
    for i, (name, message, flag) in enumerate(items, 1):
        children = [field("matchName", name)]
        if message:
            children.append(field("message", message))
        if flag:
            children.append(field(flag))
        rows.append(field("matchRowView" if message else "newMatchAvatarAndNameContainer",
                          children=children, index=i))
    return Screen(package="com.tinder", elements=rows, nodes=rows)


def test_activity_and_repeat(tmp_path):
    first = [("Ava", "", ""), ("Robin", "Hello", "")]
    assert not inbox_notes(inbox(*first), tmp_path, "dev", set())
    additions = [("Kai", "", ""), ("Alex", "Hey", ""), ("Mo", "Bye", "replyArrow")]
    changed = inbox(*additions, *first)
    text = inbox_notes(changed, tmp_path, "dev", set())
    assert "#1 new match" in text and "#2 new message" in text
    assert "#3 outgoing" in text and "#3 new" not in text
    assert "new" not in inbox_notes(changed, tmp_path, "dev", set())
    assert all("Robin" not in f.read_text() for f in tmp_path.glob("*.json"))


def test_scroll_device_and_badge(tmp_path):
    old = ("Ava", "one", "")
    new = ("Lee", "two", "")
    inbox_notes(inbox(old), tmp_path, "dev", set())
    assert not inbox_notes(inbox(new, old, top=False), tmp_path, "dev", set())
    assert not inbox_notes(inbox(new, old), tmp_path, "other", set())
    assert "new message" in inbox_notes(inbox(new, old), tmp_path, "dev", set())
    assert "explicit message badge" in inbox_notes(
        inbox(("Lee", "two", "unreadDot"), top=False), tmp_path, "dev", set())

def test_android_notification_and_inbox_share_one_delivery(tmp_path):
    from unittest.mock import Mock
    from adbagent.tinder import active_alerts
    from adbagent.notify import Notifier

    dev = Mock()
    dev.shell.side_effect = [
        "0|com.other|1|null|123\n0|com.tinder|2|null|456\n0|com.tinder|3|chat|456",
        "NotificationRecord(0x42: pkg=com.tinder user=UserHandle{0}\n"
        " android.title=String (Tinder)\n android.text=String (You matched with Kai!)",
        "NotificationRecord(0x43: pkg=com.tinder user=UserHandle{0}\n"
        " android.title=String (Alex)\n android.text=String (Hey)\n android.bigText=String (Hey)",
    ]
    alerts = active_alerts(dev)
    assert len(alerts) == 2 and dev.shell.call_count == 3
    old = [("Ava", "", ""), ("Robin", "Hello", "")]
    inbox_notes(inbox(*old), tmp_path, "dev", set())
    changed = inbox(("Kai", "", ""), ("Alex", "Hey", "unreadDot"), *old)
    transport = Mock()
    batch = "Tinder: new match: Kai\nTinder: new message from Alex: Hey"
    for _ in range(2):
        notes = inbox_notes(changed, tmp_path, "dev", set(), alerts)
        assert notes.count("#1 ") == notes.count("#2 ") == 1
        assert "Android match notification" in notes and "Android message notification" in notes
        Notifier(tmp_path, transport).notify(batch)
    Notifier(tmp_path, transport).notify("Tinder: new message from Alex: hey!")
    transport.send.assert_called_once_with(batch)


def test_ignore_unrelated_or_unsafe_notifications(tmp_path):
    from unittest.mock import Mock
    from adbagent.tinder import active_alerts

    dev = Mock()
    dev.shell.side_effect = [
        "0|com.tinder.fake|2|null|100\n0|com.tinder|3|bad;tag|100\n0|com.tinder|4|null|100",
        "NotificationRecord(0x43: pkg=com.tinder user=UserHandle{0}\n flags=GROUP_SUMMARY\n"
        " android.title=String (Alex)\n android.text=String (Hey)",
    ]
    assert not active_alerts(dev)
    assert dev.shell.call_count == 2
    dev.shell.side_effect = TimeoutError()
    assert not active_alerts(dev)
    screen = inbox(("Alex", "Hey", "replyArrow"), ("Ann", "Hello", ""), ("Kai", "", ""))
    alerts = {("Alex", "Hey"), ("Anna", "Hello"), ("Tinder", "Kai likes you")}
    assert "Android" not in inbox_notes(screen, tmp_path, "dev", set(), alerts)
