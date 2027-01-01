import unittest
from unittest.mock import patch
import base64
from io import BytesIO
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
from app import app
from inference import UNET_PATH

class TestInterface(unittest.TestCase):
    client=TestClient(app)
    def test_frontend(self):
        self.assertEqual(self.client.get('/').status_code,200)
        self.assertEqual(self.client.get('/analyse.html').status_code,200)
    def test_real_models(self):
        for model in ('baseline_combined','gradient_boosting','cnn','unet'):
            with self.subTest(model=model):
                r=self.client.post('/api/predict',data={'model':model,'demo':'levir'})
                self.assertEqual(r.status_code,200,r.text[:500])
                j=r.json();self.assertEqual(j['model_id'],model)
                mask=Image.open(BytesIO(base64.b64decode(j['mask'].split(',',1)[1])))
                self.assertEqual(mask.size,(256,256))
                self.assertEqual(sum(j['metrics'][k] for k in ('tp','fp','fn','tn')),65536)
                self.assertEqual(j['changed_pixels'],j['metrics']['tp']+j['metrics']['fp'])
                self.assertIsNone(j['surface_m2'])
    def test_threshold_invalid(self):
        self.assertEqual(self.client.post('/api/predict',data={'model':'cnn','demo':'levir','threshold':99}).status_code,400)
    def test_unet_missing(self):
        with patch('inference.UNET_PATH', UNET_PATH.with_name('__checkpoint_absent__.pt')):
            self.assertEqual(self.client.post('/api/predict',data={'model':'unet','demo':'levir'}).status_code,400)
    def test_unet_austin(self):
        r=self.client.post('/api/predict',data={'model':'unet','demo':'austin-urban'})
        self.assertEqual(r.status_code,200,r.text[:500]); j=r.json()
        self.assertEqual(j['model_id'],'unet'); self.assertIsNone(j['metrics'])
        self.assertEqual(j['threshold'],0.4)
        self.assertEqual(j['width']*j['height'],j['total_pixels'])
    def test_upload(self):
        a=Path('frontend/assets/cnn_patch-t1.png').read_bytes()
        b=Path('frontend/assets/cnn_patch-t2.png').read_bytes()
        r=self.client.post('/api/predict',data={'model':'baseline_original','pixel_size_m':'0.5'},
           files={'before':('a.png',a,'image/png'),'after':('b.png',b,'image/png')})
        self.assertEqual(r.status_code,200,r.text[:500]);j=r.json()
        self.assertIsNone(j['metrics']);self.assertAlmostEqual(j['surface_m2'],j['changed_pixels']*.25)
    def test_mismatch(self):
        def png(size):
            f=BytesIO();Image.new('RGB',size).save(f,'PNG');return f.getvalue()
        r=self.client.post('/api/predict',data={'model':'baseline_original'},
           files={'before':('a.png',png((32,32)),'image/png'),'after':('b.png',png((64,32)),'image/png')})
        self.assertEqual(r.status_code,400)
if __name__=='__main__':unittest.main()
