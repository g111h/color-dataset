import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.linalg import expm

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import stable_reference as stable
import painting_tools_adapter as painting
import pigmento_adapter as pigmento


class TestForwardModels(unittest.TestCase):
    def setUp(self):
        self.w=np.linspace(400.,700.,17)
        self.k=.2+.4*np.exp(-((self.w-520)/65)**2)
        self.s=1.1+.2*np.cos(self.w/80)
        self.rg=np.linspace(.15,.35,len(self.w))
        self.t=.6

    def test_reference_against_independent_transfer_matrix(self):
        expected=[]
        for k,s,rg in zip(self.k,self.s,self.rg):
            matrix=expm(np.array([[-k-s,s],[-s,k+s]])*self.t)
            expected.append((rg*matrix[0,0]-matrix[1,0])/(matrix[1,1]-rg*matrix[0,1]))
        np.testing.assert_allclose(stable.reflectance(self.w,self.k,self.s,self.t,self.rg),expected,atol=3e-15)

    def test_upstream_normal_regime(self):
        expected=stable.reflectance(self.w,self.k,self.s,self.t,self.rg)
        np.testing.assert_allclose(painting.reflectance(self.w,self.k,self.s,self.t,self.rg),expected,atol=3e-5,rtol=0)
        np.testing.assert_allclose(pigmento.reflectance(self.w,self.k,self.s,self.t,self.rg),expected,atol=2e-14)

    def test_zero_thickness(self):
        np.testing.assert_array_equal(stable.reflectance(self.w,self.k,self.s,0,self.rg),self.rg)

    def test_infinite_thickness_limit(self):
        ratio=self.k/self.s
        expected=1/(1+ratio+np.sqrt(ratio*(ratio+2)))
        np.testing.assert_allclose(stable.reflectance(self.w,self.k,self.s,1e4,self.rg),expected,atol=3e-15)

    def test_pure_absorption_and_scattering_limits(self):
        np.testing.assert_allclose(stable.reflectance(self.w,self.k,np.zeros_like(self.s),self.t,self.rg),
                                   self.rg*np.exp(-2*self.k*self.t),atol=2e-15)
        expected=(self.rg+(1-self.rg)*self.s*self.t)/(1+(1-self.rg)*self.s*self.t)
        np.testing.assert_allclose(stable.reflectance(self.w,np.zeros_like(self.k),self.s,self.t,self.rg),expected,atol=2e-15)

    def test_energy_balance(self):
        r,t=stable.layer_rt(self.w,self.k,self.s,self.t)
        self.assertTrue(np.all(r>=0) and np.all(t>=0) and np.all(r+t<=1+1e-14))
        r,t=stable.layer_rt(self.w,np.zeros_like(self.k),self.s,self.t)
        np.testing.assert_allclose(r+t,1,atol=2e-15)

    def test_layer_order_and_both_adapters(self):
        a=stable.Layer(self.w,self.k,self.s,.4)
        b=stable.Layer(self.w,self.k[::-1]*2,self.s*.6,.7)
        ab=stable.stack([a,b],self.rg)
        ba=stable.stack([b,a],self.rg)
        self.assertGreater(np.max(np.abs(ab-ba)),.001)
        np.testing.assert_allclose(painting.layers([a,b],self.rg),ab,atol=6e-5,rtol=0)
        np.testing.assert_allclose(pigmento.layers([a,b],self.rg),ab,atol=3e-14)

    def test_repeated_layer_adds_optical_thickness(self):
        a=stable.Layer(self.w,self.k,self.s,.4)
        double=stable.stack([a,a],self.rg)
        single=stable.reflectance(self.w,self.k,self.s,.4,self.rg)
        expected=stable.reflectance(self.w,self.k,self.s,.8,self.rg)
        np.testing.assert_allclose(double,expected,atol=3e-15)
        self.assertGreater(np.max(np.abs(double-single)),.001)

    def test_nonzero_substrate_matters(self):
        dark=stable.reflectance(self.w,self.k,self.s,self.t,np.full_like(self.rg,.1))
        light=stable.reflectance(self.w,self.k,self.s,self.t,np.full_like(self.rg,.7))
        self.assertTrue(np.all(light>dark))

    def test_upstream_mixing(self):
        k=np.stack([self.k,self.k[::-1]*2])
        s=np.stack([self.s,self.s*.6])
        weights=np.array([.35,.65])
        expected=stable.reflectance(self.w,weights@k,weights@s,self.t,self.rg)
        np.testing.assert_allclose(painting.mixing(self.w,k,s,weights,self.t,self.rg),expected,atol=3e-5,rtol=0)
        np.testing.assert_allclose(pigmento.mixing(self.w,k,s,weights,self.t,self.rg),expected,atol=2e-14)

    def test_grid_mismatch(self):
        a=stable.Layer(self.w,self.k,self.s,.4)
        b=stable.Layer(self.w+1,self.k,self.s,.4)
        for fn in [stable.stack,painting.layers,pigmento.layers]:
            with self.assertRaises(ValueError):
                fn([a,b],self.rg)

    def test_nonuniform_and_full_visible_grid(self):
        for w in [np.array([400.,403.,444.,526.,700.]),np.arange(360.,781.)]:
            k=.2+.05*np.sin(w/100)
            s=np.full_like(w,1.2)
            bg=np.full_like(w,.25)
            expected=stable.reflectance(w,k,s,.5,bg)
            np.testing.assert_allclose(painting.reflectance(w,k,s,.5,bg),expected,atol=3e-5,rtol=0)
            np.testing.assert_allclose(pigmento.reflectance(w,k,s,.5,bg),expected,atol=2e-14)

    def test_scale_nonidentifiability(self):
        for fn in [stable.reflectance,painting.reflectance,pigmento.reflectance]:
            np.testing.assert_allclose(fn(self.w,self.k,self.s,self.t,self.rg),
                                      fn(self.w,self.k*3,self.s*3,self.t/3,self.rg),atol=3e-15)

    def test_illegal_parameters(self):
        for fn in [stable.reflectance,painting.reflectance,pigmento.reflectance]:
            with self.assertRaises(ValueError):
                fn(self.w,-self.k,self.s,self.t,self.rg)


if __name__=='__main__':
    unittest.main(verbosity=2)
