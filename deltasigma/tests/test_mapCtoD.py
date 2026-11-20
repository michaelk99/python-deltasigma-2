# -*- coding: utf-8 -*-
# test_mapCtoD.py
# This module provides the tests for the mapCtoD function.
# Copyright 2014 Giuseppe Venturini
# This file is part of python-deltasigma.
#
# python-deltasigma is a 1:1 Python replacement of Richard Schreier's
# MATLAB delta sigma toolbox (aka "delsigma"), upon which it is heavily based.
# The delta sigma toolbox is (c) 2009, Richard Schreier.
#
# python-deltasigma is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# LICENSE file for the licensing terms.

"""This module provides the test class for the mapCtoD() function.
"""

from __future__ import division, print_function

import unittest
import numpy as np

import deltasigma as ds

from scipy.signal import zpk2tf
#from nose.tools import raises

class TestMapCtoD(unittest.TestCase):
    """Test class for mapCtoD()"""

    def setUp(self):
        pass

    def test_mapCtoD_1(self):
        """Test function for mapCtoD() 1/10"""
        # The first test comes straight from the DSToolbox doc
        # We map the standard continuous time DS modulator to its DT counterpart
        # and we check whether the TF is (1 - 1/z)**2
        LFc = (np.array([[0., 0.], [1., 0.]]),
               np.array([[1., -1.], [0., -1.5]]),
               np.array([[0., 1.]]),
               np.array(([[0., 0.]]))
              )
        tdac = [0, 1]
        LF, Gp = ds.mapCtoD(LFc, tdac)
        ABCD = np.vstack((np.hstack((LF[0], LF[1])),
                          np.hstack((LF[2], LF[3]))
                        ))
        H = ds.calculateTF(ABCD)
        num, den = zpk2tf(*H[0])
        self.assertTrue(np.allclose(num, [ 1., -2.,  1.], atol=1e-8, rtol=1e-5))
        self.assertTrue(np.allclose(den, [1., 0., 0.], atol=1e-8, rtol=1e-5))

    def test_mapCtoD_2(self):
        """Test function for mapCtoD() 2/10"""
        # zero delay NRZ test
        ABCDc = np.array([[0., 0.,  0., 0.04440879, -0.04440879],
                          [1., 0., -0.00578297, 0., -0.23997611],
                          [0., 1.,  0., 0., -0.67004646],
                          [0., 0.,  1., 0.,  0.]])
        tdac = np.array([[-1., -1], [0., 1.]])
        sys_d, Gp = ds.mapCtoD(ABCDc, tdac)
        ABCD = np.vstack((np.hstack((sys_d[0], sys_d[1])),
                          np.hstack((sys_d[2], sys_d[3]))
                        ))
        ABCDref = np.array([[1., 0., 0., 0.04440879, -0.04440879],
                            [0.99903645, 0.99710991, -0.0057774, 0.0221937, -0.26000208],
                            [0.49975909, 0.99903645,  0.99710991, 0.00739932, -0.79673041],
                            [0., 0., 1., 0., 0.]])
        self.assertTrue(np.allclose(ABCD, ABCDref, atol=1e-8, rtol=1e-5))

    def test_mapCtoD_3(self):
        """Test function for mapCtoD() 3/10"""
        # .1 delay NRZ
        ABCDc = np.array([[0., 0., 0., 0.0444, -0.0444],
                          [1., 0., -0.0058, 0., -0.2440],
                          [0., 1.,  0., 0., -0.6942],
                          [0., 0.,  1., 0., -0.0682]])

        tdac = np.array([[-1., -1], [0.1, 1.1]])
        sys_d, Gp = ds.mapCtoD(ABCDc, tdac)
        ABCD = np.vstack((np.hstack((sys_d[0], sys_d[1])),
                          np.hstack((sys_d[2], sys_d[3]))
                        ))
        ABCDref = np.array([[1., 0., 0., -0.0044, 0.0444, -0.0400],
                            [0.999, 0.9971, -0.0058, -0.0282, 0.0222, -0.2358],
                            [0.4998, 0.999, 0.9971, -0.0944, 0.0074, -0.7285],
                            [0., 0., 0., 0., 0., 1.],
                            [0., 0., 1., -0.0682, 0., 0.]])
        self.assertTrue(np.allclose(ABCD, ABCDref, atol=1e-4, rtol=1e-4))

    def test_mapCtoD_4(self):
        """Test function for mapCtoD() 4/10"""
        # Non-zero f0 test
        f0 = .2
        ABCDc = np.array([[0., 0., 1., -1.],
                          [1., 0., 0., -1.5],
                          [0., 1., 0., 0.]])
        tdac = np.array([0.1, 1.1])
        sys_d, Gp = ds.mapCtoD(ABCDc, tdac, f0=f0)
        ABCD = np.vstack((np.hstack((sys_d[0], sys_d[1])),
                          np.hstack((sys_d[2], sys_d[3]))
                        ))
        ABCDref = np.array([[1., 0., -0.1, 0.9355, -0.9],
                            [1., 1., -0.245, 0.4784, -1.7550],
                            [0., 0., 0., 0., 1.],
                            [0., 1., 0., 0., 0]])
        self.assertTrue(np.allclose(ABCD, ABCDref, atol=1e-4, rtol=1e-4))

    def test_mapCtoD_5(self):
        """Test function for mapCtoD() 5/10"""
        # Non-zero f0 test, short DAC pulse
        f0 = .2
        ABCDc = np.array([[0., 0., 1., -1.],
                          [1., 0., 0., -1.5],
                          [0, 1, 0, 0]])
        tdac = np.array([0.1, 0.4])
        sys_d, Gp = ds.mapCtoD(ABCDc, tdac, f0=f0)
        ABCD = np.vstack((np.hstack((sys_d[0], sys_d[1])),
                          np.hstack((sys_d[2], sys_d[3]))
                        ))
        print(ABCD)
        ABCDref = np.array([[1., 0, 0.9355, -0.3000],
                            [1., 1., 0.4784, -0.6750],
                            [0., 1., 0., 0.]])
        self.assertTrue(np.allclose(ABCD, ABCDref, atol=1e-4, rtol=1e-4))

    #@raises(ValueError)
    def test_mapCtoD_6(self):
        """Test function for mapCtoD() 6/10"""
        # wrong ni
        f0 = 0.0
        ABCDc = np.array([[0., 0., 1., -1.],
                          [1., 0., 0., -1.5],
                          [0, 1, 0, 0]])
        tdac = np.array([0.1, 0.4, 0.1, 3.])

        with self.assertRaises(ValueError):
            sys_d, Gp = ds.mapCtoD(ABCDc, tdac, f0=f0)

    def test_mapCtoD_7(self):
        """Test function for mapCtoD() 7/10"""
        # TWO DAC timings. Every case above has one, which is what let a
        # scalar `and` stand in for an elementwise `&`: with one timing the
        # operands are size-1 arrays and Python is happy to take their truth
        # value. With two it raised
        #   ValueError: The truth value of an array with more than one
        #   element is ambiguous
        # and two timings are the ordinary case, since excess loop delay adds
        # the extra direct-feedback DAC.
        ntf = ds.synthesizeNTF(4, 256, 0)
        ABCDc, tdac2 = ds.realizeNTF_ct(ntf, 'FB', np.array([0., 1.]) + 1.)
        self.assertEqual(np.asarray(tdac2).shape[0], 3)   # marker + 2 timings
        sys_d, Gp = ds.mapCtoD(ds.partitionABCD(np.asarray(ABCDc)), tdac2)
        # The mapped system must reproduce the NTF it came from.
        ABCD = np.vstack((np.hstack((sys_d[0], sys_d[1])),
                          np.hstack((sys_d[2], sys_d[3]))))
        ntf_d, _ = ds.calculateTF(ABCD)
        f = np.linspace(0., 0.5, 1001)
        z = np.exp(2j * np.pi * f)
        got = np.abs(ds.evalTF(ntf_d, z))
        want = np.abs(ds.evalTF(ntf, z))
        m = want > 1e-3
        self.assertTrue(np.allclose(got[m], want[m], atol=1e-6, rtol=1e-4))

    def test_mapCtoD_8(self):
        """Test function for mapCtoD() 8/10"""
        # A complex loop filter with one sample of excess loop delay, as
        # realizeQNTF_ct returns it for synthesizeQNTF(2, 32, 1/16, -50, -10)
        # and tdac [1 2]. Its integrator poles sit at j*theta, which makes
        # I - expm(-Ac) well conditioned, so _B2formula takes its direct
        # branch. Reference from MATLAB R2024b with delsig 2020.0:
        #   [Ac, Bc, Cc, Dc] = partitionABCD(ABCDc);
        #   [sys_d, Gp] = mapCtoD(ss(Ac, Bc, Cc, Dc), tdac2);
        #   ABCD = [sys_d.a sys_d.b; sys_d.c sys_d.d];
        ABCDc = np.array([[complex(4.5136318557352126e-17, 0.44938031183104343), complex(0.0, 0.0), complex(0.9177935135043289, 0.0), complex(-0.6873613851591912, -0.620208201401433), complex(0.0, 0.0)],
             [complex(1.0, 0.0), complex(-1.6294841862226005e-17, 0.33601785156640485), complex(0.0, 0.0), complex(-1.9758656437979276, -1.2841480166933303), complex(0.0, 0.0)],
             [complex(0.0, 0.0), complex(1.0, 0.0), complex(0.0, 0.0), complex(0.0, 0.0), complex(-1.742248283171678, -0.72166286791095)]])
        tdac2 = np.array([[-1., -1.], [1., 2.], [0.5, 1.5]])
        ref = np.array([[complex(0.900716472438935, 0.4344074542145442), complex(0.0, 0.0), complex(-0.5274339911092114, -0.7514052573994316), complex(0.8872136433203106, 0.20277207344062148), complex(0.0, 0.0)],
             [complex(0.9233849111537685, 0.38247855349056636), complex(0.9440751822610858, 0.32973026891490814), complex(-1.975709293600099, -1.9757092936001013), complex(0.44123924165451195, 0.11825848302514308), complex(0.0, 0.0)],
             [complex(0.0, 0.0), complex(0.0, 0.0), complex(0.0, 0.0), complex(0.0, 0.0), complex(1.0, 0.0)],
             [complex(0.0, 0.0), complex(1.0, 0.0), complex(-1.742248283171678, -0.72166286791095), complex(0.0, 0.0), complex(0.0, 0.0)]])
        sys_d, Gp = ds.mapCtoD(ds.partitionABCD(ABCDc, 3), tdac2)
        ABCD = np.vstack((np.hstack((sys_d[0], sys_d[1])),
                          np.hstack((sys_d[2], sys_d[3]))))
        self.assertEqual(ABCD.shape, ref.shape)
        self.assertTrue(np.allclose(ABCD, ref, atol=1e-12))

    def test_mapCtoD_9(self):
        """Test function for mapCtoD() 9/10"""
        # A real loop filter with leaky integrators, whose I - expm(-Ac) is
        # well conditioned too, so the same branch runs for a real system.
        # Reference from MATLAB R2024b with delsig 2020.0, as in test 8. Two
        # outputs matter: with one, mapCtoD.m puts Bc in the input column
        # instead of its ZOH equivalent, and the port always returns Gp.
        Ac = np.array([[-0.3, 0.], [1., -0.2]])
        Bc = np.array([[1., -0.7, 0.], [0., -0.4, 0.]])
        Cc = np.array([[0., 1.]])
        Dc = np.array([[0., 0., -0.25]])
        tdac2 = np.array([[-1., -1.], [1., 2.], [0.5, 1.5]])
        ref = np.array([[0.740818220681718, 0.0, -0.6047574850759915, 0.8639392643942737, 0.0],
             [0.7791253239626398, 0.8187307530779819, -0.6593872853547544, 0.42406970215816914, 0.0],
             [0.0, 0.0, 0.0, 0.0, 1.0],
             [0.0, 1.0, -0.25, 0.0, 0.0]])
        sys_d, Gp = ds.mapCtoD((Ac, Bc, Cc, Dc), tdac2)
        ABCD = np.vstack((np.hstack((sys_d[0], sys_d[1])),
                          np.hstack((sys_d[2], sys_d[3]))))
        self.assertEqual(ABCD.shape, ref.shape)
        self.assertTrue(np.allclose(ABCD, ref, atol=1e-12))

    def test_mapCtoD_10(self):
        """Test function for mapCtoD() 10/10"""
        # A direct DAC whose pulse starts a whole period late, [1, 2]. Its
        # direct term needs extra states and nothing else in A, as in
        # mapCtoD.m. Reference from MATLAB R2024b with delsig 2020.0.
        Ac = np.array([[-0.3, 0.], [1., -0.2]])
        Bc = np.array([[1., -0.7, 0.], [0., -0.4, 0.]])
        Cc = np.array([[0., 1.]])
        Dc = np.array([[0., 0., -0.25]])
        tdac2 = np.array([[-1., -1.], [1., 2.], [1., 2.]])
        ref = np.array([[0.74081822068171799, 0, -0.60475748507599147, 0, 0.86393926439427371, 0],
             [0.77912532396263978, 0.81873075307798193, -0.65938728535475444, 0, 0.42406970215816914, 0],
             [0, 0, 0, 0, 0, 1],
             [0, 0, 1, 0, 0, 0],
             [0, 1, 0, -0.25, 0, 0]])
        sys_d, Gp = ds.mapCtoD((Ac, Bc, Cc, Dc), tdac2)
        ABCD = np.vstack((np.hstack((sys_d[0], sys_d[1])),
                          np.hstack((sys_d[2], sys_d[3]))))
        self.assertEqual(ABCD.shape, ref.shape)
        self.assertTrue(np.allclose(ABCD, ref, atol=1e-12))
