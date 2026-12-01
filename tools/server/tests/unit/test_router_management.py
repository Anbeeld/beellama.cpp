import os
import tempfile

from utils import ServerPreset


NO_PRELOAD_SERVER_PRESETS = True


def _model_ids(server, path, headers) -> set[str]:
    response = server.make_request("GET", path, headers=headers)
    assert response.status_code == 200
    return {item["id"] for item in response.body.get("data", [])}


def test_router_reload_uses_authenticated_get():
    handle, preset_path = tempfile.mkstemp(prefix="router-reload-", suffix=".ini")
    os.close(handle)
    server = ServerPreset.router()
    server.models_preset = preset_path
    server.api_key = "sk-router-reload-secret"
    auth = {"Authorization": f"Bearer {server.api_key}"}

    try:
        with open(preset_path, "w", encoding="utf-8") as preset:
            preset.write(
                "[model-reload-a]\n"
                "hf-repo = ggml-org/test-model-stories260K\n\n"
                "[model-reload-b]\n"
                "hf-repo = ggml-org/test-model-stories260K-infill\n"
            )
        server.start()
        initial_ids = _model_ids(server, "/models", auth)
        assert {"model-reload-a", "model-reload-b"} <= initial_ids

        with open(preset_path, "w", encoding="utf-8") as preset:
            preset.write(
                "[model-reload-b]\n"
                "hf-repo = ggml-org/test-model-stories260K-infill\n\n"
                "[model-reload-c]\n"
                "hf-repo = ggml-org/test-model-stories260K\n"
            )

        reload_path = "/v1/models?reload=true"
        assert server.make_request("GET", reload_path).status_code == 401
        assert server.make_request(
            "GET",
            reload_path,
            headers={"Authorization": "Bearer wrong"},
        ).status_code == 401

        assert _model_ids(server, "/models", auth) == initial_ids
        assert _model_ids(server, "/models?reload=", auth) == initial_ids

        final_ids = _model_ids(server, reload_path, auth)
        assert "model-reload-a" not in final_ids
        assert {"model-reload-b", "model-reload-c"} <= final_ids
        assert _model_ids(server, "/models", auth) == final_ids
        assert server.make_request("POST", "/models/reload", data={}, headers=auth).status_code == 404
    finally:
        server.stop()
        os.remove(preset_path)
