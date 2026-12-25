"""Allowlisted, bounded in-process multipart transport to the existing API."""
import base64
import binascii
import io
from werkzeug.datastructures import MultiDict

MAX_BYTES = 100 * 1024 * 1024
MAX_ENTRY_BYTES = 15 * 1024 * 1024
PATHS = {"/api/predict": {"model", "image", "sample_id", "explain"},
         "/api/batch": {"model", "images", "sample_ids"}}

def dispatch(app, request):
    rid = request.get("id") if isinstance(request, dict) else None
    def reply(status, payload):
        return {"id": rid, "ok": 200 <= status < 300, "status": status, "payload": payload}
    try:
        if not isinstance(rid, str) or not 1 <= len(rid) <= 100:
            raise ValueError("Invalid request identifier.")
        path, entries = request.get("path"), request.get("entries")
        if not isinstance(path, str) or path not in PATHS or not isinstance(entries, list) or len(entries) > 110:
            raise ValueError("Invalid request.")
        fields = MultiDict()
        total = 0
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("name") not in PATHS[path]:
                raise ValueError("Unknown form field.")
            name = entry["name"]
            if "text" in entry:
                if name in {"image", "images"} or not isinstance(entry["text"], str) or len(entry["text"]) > 250:
                    raise ValueError("Invalid text field.")
                fields.add(name, entry["text"])
                continue
            if name not in {"image", "images"}:
                raise ValueError("Unexpected file field.")
            filename, encoded = entry.get("filename"), entry.get("base64")
            if not isinstance(filename, str) or not 1 <= len(filename) <= 250 or not isinstance(encoded, str):
                raise ValueError("Invalid upload.")
            limit = MAX_BYTES if path == "/api/batch" and filename.lower().endswith(".zip") else MAX_ENTRY_BYTES
            if len(encoded) > ((limit + 2) // 3) * 4 or len(encoded) > ((MAX_BYTES - total + 2) // 3) * 4:
                raise ValueError("Upload exceeds configured limit.")
            try:
                raw = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError):
                raise ValueError("Invalid file encoding.")
            total += len(raw)
            if len(raw) > limit or total > MAX_BYTES:
                raise ValueError("Upload exceeds configured limit.")
            fields.add(name, (io.BytesIO(raw), filename))
        with app.test_client() as client:
            response = client.post(path, data=fields, content_type="multipart/form-data")
            return reply(response.status_code, response.get_json(silent=True) or {"error": "Invalid server response."})
    except (ValueError, TypeError) as exc:
        return reply(400, {"error": str(exc)})
    except Exception:
        app.logger.exception("Streamlit transport failure")
        return reply(500, {"error": "Unexpected server error. Check terminal logs."})
