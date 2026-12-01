import unittest
from unittest.mock import patch
import sys
from types import SimpleNamespace
import numpy as np
from main_live_macos import pixel_rect, mask_bgra, next_view, accessibility_trusted

class MacOverlayTests(unittest.TestCase):
    def test_retina(self):
        self.assertEqual(pixel_rect([200,100,400,80],(2880,1800),(1440,900)),(100,50,200,40))
    def test_non_retina(self):
        self.assertEqual(pixel_rect([200,100,400,80],(1440,900),(1440,900)),(200,100,400,80))
    def test_independent_axis_scale(self):
        self.assertEqual(pixel_rect([0,0,300,200],(300,200),(150,80)),(0,0,150,80))
    def test_invalid_geometry(self):
        for b in ([-1,0,4,4],[0,0,0,4],[0,0,101,4],[0,float('nan'),4,4]):
            with self.assertRaises(ValueError): pixel_rect(b,(100,100),(50,50))
    def test_mask_alpha_and_source_integrity(self):
        a=np.array([[0,255],[255,0]],dtype=np.uint8); old=a.copy()
        for alternate in (False,True):
            rgba=mask_bgra(a,alternate)
            self.assertTrue(np.array_equal(rgba[:,:,3],a))
            self.assertTrue(np.all(rgba[a==0]==0))
            self.assertTrue(np.array_equal(a,old))
    def test_stage_switching(self):
        self.assertEqual(next_view(5,1,'2'),(2,0))
        self.assertEqual(next_view(2,0,'2'),(2,1))
        self.assertEqual(next_view(2,1,'2'),(2,0))
        self.assertEqual(next_view(0,0,'0'),(0,0))
        with self.assertRaises(ValueError): next_view(5,0,'6')

    def test_accessibility_applicationservices(self):
        for trusted in (True, False):
            with patch.dict(sys.modules, {"ApplicationServices": SimpleNamespace(AXIsProcessTrusted=lambda: trusted)}):
                self.assertEqual(accessibility_trusted(SimpleNamespace()), trusted)
    def test_accessibility_missing_binding(self):
        with patch.dict(sys.modules, {"ApplicationServices": None}):
            self.assertFalse(accessibility_trusted(SimpleNamespace()))
            self.assertTrue(accessibility_trusted(SimpleNamespace(AXIsProcessTrusted=lambda: True)))
    def test_accessibility_check_failure(self):
        def fail():
            raise RuntimeError("Native permission check failed")
        with patch.dict(sys.modules, {"ApplicationServices": SimpleNamespace(AXIsProcessTrusted=fail)}):
            self.assertFalse(accessibility_trusted(SimpleNamespace()))

if __name__=='__main__': unittest.main()
