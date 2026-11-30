"""Tests de los datos de la animación de MCP (animaciones/protocolo_mcp.py).

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_mcp.py -v
"""

import importlib.util
import json
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
D = json.loads((RAIZ / "animaciones" / "datos_mcp.json").read_text(encoding="utf-8"))


def _script():
    spec = importlib.util.spec_from_file_location(
        "build_mcp_anim_data", RAIZ / "scripts" / "build_mcp_anim_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tres_tools_con_esquema():
    assert [t["name"] for t in D["tools"]] == ["consultar_sql", "cliente_por_id", "resumen_album"]
    assert all(t["inputSchema"]["type"] == "object" for t in D["tools"])


def test_llm_recibe_el_mismo_esquema():
    for t, f in zip(D["tools"], D["tools_llm"], strict=True):
        assert f["type"] == "function"
        assert f["function"]["name"] == t["name"]
        assert f["function"]["description"] == t["description"]
        assert f["function"]["parameters"] == t["inputSchema"]


def test_call_coincide_con_sql_directo_y_demo():
    s = D["sql_directo"]
    esperado = (f"{s['nombre']} | {s['pais']} | {s['ciudad']} | "
                f"{s['facturas']} facturas | {s['total']:.2f} total")
    assert D["call"]["text"] == esperado
    assert D["call"]["text"] == "Luís Gonçalves | Brazil | São José dos Campos | 7 facturas | 39.62 total"
    assert D["call"]["isError"] is False
    assert D["call"]["request"] == {"name": "cliente_por_id", "arguments": {"id_cliente": 1}}


def test_drop_bloqueado():
    assert D["bloqueo"]["request"]["arguments"] == {"query": "DROP TABLE Customer"}
    assert D["bloqueo"]["text"] == "Consulta bloqueada: DROP no está permitido (solo SELECT)."


def test_initialize_real():
    assert D["initialize"]["serverInfo"]["name"] == "Servidor Facturación Chinook"
    assert D["initialize"]["protocolVersion"]
    assert "tools" in D["initialize"]["capabilities"]


def test_papeles_caben():
    claves = {"initialize", "initialize_res", "tools_list", "tools_list_res",
              "call", "call_res", "bloqueo", "bloqueo_res"}
    assert set(D["papeles"]) == claves
    for clave, lineas in D["papeles"].items():
        assert 1 <= len(lineas) <= 6, clave
        assert all(len(linea) <= 46 for linea in lineas), (clave, lineas)


def test_papeles_conservan_la_estructura_real():
    # Recortados, pero con el anidamiento de JSON-RPC: params, serverInfo y content
    pp = {k: "\n".join(v) for k, v in D["papeles"].items()}
    for k in ("initialize", "call", "bloqueo"):
        assert '"params": {' in pp[k], k
    assert '"serverInfo"' in pp["initialize_res"]
    assert '"capabilities": {' in pp["initialize_res"]
    for k in ("call", "bloqueo"):
        assert '"arguments"' in pp[k], k
    for k in ("call_res", "bloqueo_res"):
        assert '"content": [' in pp[k] and '"isError": false' in pp[k], k


def test_sin_red_no_escribe(monkeypatch, tmp_path):
    mod = _script()
    salida = tmp_path / "datos.json"
    monkeypatch.setattr(mod, "SALIDA", salida)
    monkeypatch.setattr(mod, "CHINOOK_PATH", str(tmp_path / "no_existe.sqlite"))

    def sin_red(*a, **k):
        raise OSError("sin red")

    monkeypatch.setattr(mod, "descargar_chinook", sin_red)
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert "no se pudo descargar Chinook" in str(e.value)
    assert not salida.exists()
