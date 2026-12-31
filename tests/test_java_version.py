import pytest
import scyjava as sj
from jpype import JVMNotFoundException

import imagej


@pytest.fixture
def system_java(monkeypatch):
    """Pretend that the JVM is not started and that fetching Java is disabled."""
    monkeypatch.setattr(sj, "jvm_started", lambda: False)
    monkeypatch.setattr(sj.config, "get_fetch_java", lambda: "never")


@pytest.mark.parametrize(
    "version, major, unlock",
    [((1, 8, 0), 1, False), ((11, 0, 9, 1), 11, True), ((21, 0, 12), 21, True)],
)
def test_system_java_version(monkeypatch, system_java, version, major, unlock):
    options = []
    monkeypatch.setattr(sj, "jvm_version", lambda: version)
    monkeypatch.setattr(sj.config, "add_option", options.append)

    assert imagej._guess_java_version() == major
    assert imagej._prepare_to_unlock_modules() is unlock
    assert bool(options) is unlock


@pytest.mark.parametrize("error", [JVMNotFoundException, RuntimeError])
def test_system_java_version_unknown(monkeypatch, system_java, error):
    def fail():
        raise error("no Java")

    monkeypatch.setattr(sj, "jvm_version", fail)

    assert imagej._guess_java_version() is None
    assert imagej._prepare_to_unlock_modules() is False
