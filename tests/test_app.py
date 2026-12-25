"""API contract tests. A test double checks transport, not trained model accuracy."""
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image
from app import create_app, SAMPLE_BY_ID
from inference import MODELS, CLASSES, RUN_ID, SatellitePredictor, InvalidImage, decode_rgb

def image_bytes(fmt="PNG"):
    buf = io.BytesIO()
    Image.new("RGB", (92, 75), (45, 120, 70)).save(buf, format=fmt)
    return buf.getvalue()

class FakePredictor:
    def status(self):
        return {"metadata_ok": True, "message": "Test double", "models": {m: {"available": True} for m in MODELS}}
    def predict_many(self, images, name):
        assert all(im.size == (64, 64) for im in images)
        return [[0.01, 0.04, 0.93, 0.02] for im in images]

class GradcamDouble(FakePredictor):
    def explain(self, image, name, class_index):
        assert image.size == (64,64) and class_index == 2
        return {"method": "test double", "class_name": "green_area", "active": True}

class API(unittest.TestCase):
    def setUp(self):
        self.client = create_app(FakePredictor()).test_client()

    def test_home_and_static(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"SatelliteLens", r.data)
        self.assertEqual(self.client.get("/static/js/app.js").status_code, 200)

    def test_status(self):
        self.assertEqual(self.client.get("/api/models").status_code, 200)
        self.assertEqual(self.client.get("/api/health").json["status"], "ok")

    def test_single_upload(self):
        r = self.client.post("/api/predict", data={"model":"MobileNetV2","image":(io.BytesIO(image_bytes()),"img.png")})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json["class_name"], "green_area")
        self.assertAlmostEqual(r.json["confidence"], .93)
        self.assertEqual((r.json["width"], r.json["height"]), (92,75))
        self.assertAlmostEqual(sum(r.json["probabilities"].values()), 1)

    def test_gradcam_api(self):
        client = create_app(GradcamDouble()).test_client()
        r = client.post("/api/predict", data={"model":"MobileNetV2","sample_id":"0","explain":"1"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json["gradcam"]["class_name"], r.json["class_name"])

    def test_gradcam_failure_preserves_prediction(self):
        r = self.client.post("/api/predict", data={"model":"ResNet50","sample_id":"0","explain":"1"})
        self.assertEqual(r.status_code,200)
        self.assertIn("gradcam_error", r.json)
        self.assertEqual(r.json["class_name"], "green_area")

    def test_sample(self):
        r=self.client.post("/api/predict",data={"model":"ResNet50","sample_id":next(iter(SAMPLE_BY_ID))})
        self.assertEqual(r.status_code,200)

    def test_bad_single(self):
        self.assertEqual(self.client.post("/api/predict",data={"model":"Invalid"}).status_code,400)
        self.assertEqual(self.client.post("/api/predict",data={"model":"ResNet50","image":(io.BytesIO(b"broken"),"broken.jpg")}).status_code,400)
        self.assertEqual(self.client.post("/api/predict",data={"model":"ResNet50","sample_id":"missing"}).status_code,400)

    def test_batch_with_error(self):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
            z.writestr("nested/a.png",image_bytes())
            z.writestr("../not-extracted.jpg",image_bytes("JPEG"))
            z.writestr("broken.png",b"bad")
            z.writestr("notes.txt","ignore")
        buf.seek(0)
        r=self.client.post("/api/batch",data={"model":"EfficientNetB0","images":[(buf,"batch.zip"),(io.BytesIO(image_bytes()),"single.png")],"sample_ids":["0","1"]})
        self.assertEqual(r.status_code,200,r.json)
        self.assertEqual(r.json["total"],6)
        self.assertEqual(r.json["succeeded"],5)
        self.assertEqual(r.json["failed"],1)
        self.assertTrue(any(row.get("error") for row in r.json["results"]))
        self.assertTrue(any(row["filename"]=="not-extracted.jpg" for row in r.json["results"]))

    def test_invalid_zip(self):
        r=self.client.post("/api/batch",data={"model":"ResNet50","images":(io.BytesIO(b"bad"),"bad.zip")})
        self.assertEqual(r.status_code,400)

    def test_limit(self):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,"w") as z:
            for i in range(101):z.writestr(f"{i}.png",image_bytes())
        buf.seek(0)
        r=self.client.post("/api/batch",data={"model":"MobileNetV2","images":(buf,"batch.zip")})
        self.assertEqual(r.status_code,400)

    def test_real_missing_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            real=create_app(SatellitePredictor(Path(tmp))).test_client()
            self.assertFalse(real.get("/api/models").json["metadata_ok"])
            r=real.post("/api/predict",data={"model":"MobileNetV2","sample_id":"0"})
            self.assertEqual(r.status_code,503)
            self.assertIn("metadata",r.json["error"])

    def test_metadata_class_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"model_metadata.json"
            meta={"class_names":list(reversed(CLASSES)),"source_size":64,"input_size":160,"run_id":RUN_ID,
                  "models":{m:{"file":m+".keras","stage":"finetune"} for m in MODELS}}
            p.write_text(json.dumps(meta))
            self.assertFalse(SatellitePredictor(Path(tmp)).status()["metadata_ok"])
            meta["class_names"]=list(CLASSES);p.write_text(json.dumps(meta))
            self.assertTrue(SatellitePredictor(Path(tmp)).status()["metadata_ok"])

if __name__=="__main__":
    unittest.main()
