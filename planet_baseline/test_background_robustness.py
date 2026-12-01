"""Background interventions must preserve foreground pixels and be repeatable."""
import unittest
import numpy as np
from background_robustness import perturb,CONDITIONS

class BackgroundTests(unittest.TestCase):
    def test_foreground_identity_and_reproducibility(self):
        images=np.random.default_rng(2).integers(0,256,(8,16,16,3),dtype=np.uint8)
        mask=np.ones((8,16,16),dtype=bool);mask[:,4:12,4:12]=False
        for c in CONDITIONS:
            result=perturb(images,mask,c,123)
            np.testing.assert_array_equal(result[~mask],images[~mask])
            np.testing.assert_array_equal(result,perturb(images,mask,c,123))
            if c=='clean':np.testing.assert_array_equal(result,images)
            else:self.assertTrue(np.any(result[mask]!=images[mask]))
    def test_tint_dose_and_flicker(self):
        images=np.zeros((4,16,16,3),dtype=np.uint8);mask=np.ones(images.shape[:-1],dtype=bool)
        a=perturb(images,mask,'tint25',1);b=perturb(images,mask,'tint50',1)
        self.assertGreater(b.mean(),a.mean())
        f=perturb(images,mask,'flicker50',1)
        self.assertFalse(np.array_equal(f[0],f[1]))
        with self.assertRaises(ValueError):perturb(images,mask,'bad',1)

if __name__=='__main__':unittest.main()
