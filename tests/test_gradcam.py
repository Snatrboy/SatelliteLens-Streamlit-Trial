"""TensorFlow Grad-CAM smoke test with a tiny known Keras model; no training data needed."""
import base64
import io
import unittest
from pathlib import Path
from PIL import Image

from inference import SatellitePredictor

try:
    import tensorflow as tf
    import numpy as np
except ImportError:
    tf = None

@unittest.skipIf(tf is None, "TensorFlow is not installed")
class RealGradientTest(unittest.TestCase):
    def test_positive_gradient_and_flat_activation(self):
        inp = tf.keras.Input((160,160,3))
        fmap = tf.keras.layers.Conv2D(2, 3, strides=16, padding="same", activation="relu",
                     kernel_initializer="ones", bias_initializer="zeros")(inp)
        backbone = tf.keras.Model(inp, fmap, name="backbone")
        classifier = tf.keras.Sequential([
             tf.keras.layers.GlobalAveragePooling2D(),
             tf.keras.layers.Dropout(.3),
             tf.keras.layers.Dense(4, activation="softmax", dtype="float32", use_bias=False)
        ], name="classifier")
        outer_in = tf.keras.Input((160,160,3))
        model = tf.keras.Model(outer_in, classifier(backbone(outer_in, training=False)))
        classifier.layers[-1].kernel.assign([[.0001,-.0001,0,0],[.0001,-.0001,0,0]])
        provider=SatellitePredictor(Path("."))
        provider._tf=tf
        provider._load=lambda name: model
        image=Image.new("RGB",(64,64),(35,100,10))
        probs=provider.predict_many([image],"EfficientNetB0")[0]
        self.assertEqual(int(np.argmax(probs)),0)
        positive=provider.explain(image,"EfficientNetB0",0)
        flat=provider.explain(image,"EfficientNetB0",1)
        self.assertTrue(positive["active"])
        self.assertFalse(flat["active"])
        self.assertEqual(positive["feature_width"],10)
        for key in ("original","heatmap","overlay"):
            data=base64.b64decode(positive[key].split(",",1)[1])
            with Image.open(io.BytesIO(data)) as im:
                self.assertEqual(im.size,(160,160))
                im.verify()
        self.assertEqual(flat["overlay"],flat["original"])
