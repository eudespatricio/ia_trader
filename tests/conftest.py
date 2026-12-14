"""Isola os testes do banco real de microestrutura, market_cache.db e .env de produção."""
import os
import shutil

import pytest


@pytest.fixture(scope="session")
def _isolated_market_db_template(tmp_path_factory):
    from data.data_loader import DataLoader

    tpl_db = tmp_path_factory.mktemp("market_db_tpl") / "market_cache.db"
    DataLoader(db_path=str(tpl_db))
    return tpl_db


@pytest.fixture(autouse=True)
def _no_real_microstructure_db(monkeypatch, tmp_path_factory):
    from agents import tape_reading_agent as tra
    monkeypatch.setattr(tra, "MICROSTRUCTURE_DB", os.path.join(str(tmp_path_factory.getbasetemp()), "no_micro.db"))


@pytest.fixture(autouse=True)
def _isolate_prod_db_and_env(monkeypatch, tmp_path_factory, _isolated_market_db_template):
    import flask_interface
    from agents import regime_classifier
    from agents.golden_pot_agent import GoldenPotAgent
    from data.data_loader import DataLoader

    iso_dir = tmp_path_factory.mktemp("prod_iso")
    iso_db = str(iso_dir / "market_cache.db")
    shutil.copyfile(str(_isolated_market_db_template), iso_db)
    iso_env = iso_dir / ".env"
    iso_env.write_text("", encoding="utf-8")

    orig_env = dict(os.environ)

    monkeypatch.setattr(DataLoader, "DEFAULT_DB_PATH", iso_db)
    monkeypatch.setattr(GoldenPotAgent, "DEFAULT_DB_PATH", iso_db)
    monkeypatch.setattr(regime_classifier, "DEFAULT_DB_PATH", iso_db)
    monkeypatch.setattr(flask_interface, "DB_PATH", iso_db)
    monkeypatch.setattr(flask_interface, "ENV_FILE_PATH", str(iso_env))
    monkeypatch.setattr(flask_interface, "MICRO_DB_PATH", str(iso_dir / "no_micro.db"))

    monkeypatch.setattr(flask_interface, "_SQLITE_METRICS_CACHE", None)
    monkeypatch.setattr(flask_interface, "_EVO_CACHE", None)
    flask_interface._DELIB_CACHE.clear()
    flask_interface._CHART_STRUCTURE_CACHE.clear()

    try:
        yield
    finally:
        flask_interface._DELIB_CACHE.clear()
        flask_interface._CHART_STRUCTURE_CACHE.clear()
        for key in list(os.environ.keys()):
            if key not in orig_env:
                del os.environ[key]
        for key, val in orig_env.items():
            if os.environ.get(key) != val:
                os.environ[key] = val
