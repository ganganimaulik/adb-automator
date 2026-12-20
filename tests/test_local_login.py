from unittest.mock import Mock

import pytest

from adbagent.config import Config
from adbagent.device import Device
from adbagent.safety import sensitive_screen
from adbagent.screen import Element, Screen


@pytest.fixture
def phone(monkeypatch):
    monkeypatch.setenv("ADBAGENT_AUTH_SERIAL", "test-device")
    monkeypatch.setenv("ADBAGENT_AUTH_PACKAGE", "test.app")
    monkeypatch.setattr("adbagent.device.time.sleep", lambda _: None)
    dev = Device(Config())
    dev._d = Mock(serial="test-device")
    dev._d.return_value.count = 1
    return dev


@pytest.mark.parametrize("kind", ["PASSWORD", "PIN", "OTP"])
def test_local_entry(phone, monkeypatch, kind):
    monkeypatch.setenv("ADBAGENT_" + kind, "001234")
    monkeypatch.setenv("ADBAGENT_" + kind + "_FIELD", "entry")
    monkeypatch.setenv("ADBAGENT_" + kind + "_SUBMIT", "login")
    field = Element(cls="android.widget.EditText", package="test.app",
                    resource_id_raw="test.app:id/entry")
    screen = Screen(package="test.app", elements=[field])
    assert sensitive_screen(screen)
    phone._d.serial = "other"
    assert not phone.fill_login(screen)
    phone._d.serial = "test-device"
    screen.package = "other"
    assert not phone.fill_login(screen)
    screen.package = "test.app"
    field.hint = "CVV"
    assert not phone.fill_login(screen)
    phone._d.assert_not_called()
    field.hint = ""
    assert phone.fill_login(screen)
    assert not phone.fill_login(screen)
    phone._d.return_value.set_text.assert_called_once_with("001234", timeout=1)
    phone._d.return_value.click.assert_called_once_with(timeout=1)


@pytest.mark.parametrize("password", [True, False])
def test_locked_phone_attempts_once(phone, monkeypatch, password):
    monkeypatch.setenv("ADBAGENT_UNLOCK", "0123")
    phone.is_locked = Mock(return_value=True)
    phone.is_awake = Mock(return_value=True)
    phone.press = Mock()
    controls = {}

    def select(packageName, resourceId):
        assert packageName == "com.android.systemui"
        obj = controls.setdefault(resourceId.split("/")[-1], Mock())
        obj.exists.return_value = password if resourceId.endswith("passwordEntry") else True
        return obj

    phone._d.side_effect = select
    phone.wake()
    phone.wake()
    if password:
        controls["passwordEntry"].set_text.assert_called_once_with("0123", timeout=1)
        phone.press.assert_called_once_with("enter")
    else:
        for digit in "0123":
            controls["key" + digit].click.assert_called_once_with(timeout=1)
        controls["key_enter"].click.assert_called_once_with(timeout=1)
