import base64
import io
import unittest
import zipfile
from app import create_app
from streamlit_transport import dispatch
from streamlit_frontend import assets
from test_app import GradcamDouble, image_bytes

def txt(name, value):
    return {"name": name, "text": value}

def file(name, filename, data):
    return {"name": name, "filename": filename, "base64": base64.b64encode(data).decode()}

class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app(GradcamDouble())
    def call(self, path, entries):
        return dispatch(self.app, {"id": "test-123", "path": path, "entries": entries})
    def test_upload_all_models(self):
        for m in ("MobileNetV2","EfficientNetB0","ResNet50"):
            r = self.call("/api/predict",[txt("model",m),file("image","img.png",image_bytes()),txt("explain","1")])
            self.assertTrue(r["ok"],r)
            self.assertEqual(r["id"],"test-123")
            self.assertEqual(r["payload"]["class_name"],"green_area")
            self.assertIn("gradcam",r["payload"])
    def test_sample(self):
        self.assertTrue(self.call("/api/predict",[txt("model","MobileNetV2"),txt("sample_id","0")])["ok"])
    def test_mixed_batch(self):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,"w") as z:
            z.writestr("nested/img.png",image_bytes())
            z.writestr("broken.png",b"bad")
        r=self.call("/api/batch",[txt("model","ResNet50"),file("images","test.zip",buf.getvalue()),file("images","img.png",image_bytes()),txt("sample_ids","0")])
        self.assertTrue(r["ok"],r)
        self.assertEqual(r["payload"]["total"],4)
        self.assertEqual(r["payload"]["succeeded"],3)
    def test_invalid_input(self):
        self.assertEqual(self.call("/api/unknown",[])["status"],400)
        self.assertEqual(self.call("/api/predict",[{"name":"image","filename":"bad.png","base64":"!!"}])["status"],400)
        self.assertEqual(self.call("/api/batch",[txt("unexpected","value")])["status"],400)
    def test_missing_weights(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from inference import SatellitePredictor
        with TemporaryDirectory() as d:
            r=dispatch(create_app(SatellitePredictor(Path(d))),{"id":"x","path":"/api/predict","entries":[txt("model","ResNet50"),txt("sample_id","0")]})
            self.assertEqual(r["status"],503)
    def test_frontend_assets(self):
        html, css, js=assets()
        for page in ("home","single","batch","models","dataset"):
            self.assertIn('data-page="'+page+'"',html)
        self.assertIn("app/static/evaluation/",js)
        self.assertIn("bridge.request(path,form)",js)
        self.assertIn("setTriggerValue",js)
        self.assertIn("min-height:100dvh",css)
