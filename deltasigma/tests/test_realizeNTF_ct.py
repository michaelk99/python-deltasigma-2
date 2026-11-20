# -*- coding: utf-8 -*-
# test_realizeNTF_ct.py
# This module provides the tests for the realizeNTF_ct function.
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

"""This module provides the test class for the realizeNTF_ct() function.
"""

import unittest
import numpy as np
import deltasigma as ds

#from nose.tools import raises

class TestRealizeNTF_CT(unittest.TestCase):
    """Test class for realizeNTF_ct()"""

    def setUp(self):
        # FB NRTZ 0 delay tdac default
        self.ntf = (np.array([1., 1.]), np.array([0., 0.]), 1)
        self.ABCDc_ref1 = np.array(((0, 0, 1, -1),
                                   (1, 0, 0, -1.5),
                                   (0, 1, 0, 0)), dtype=np.float64)
        self.tdac2_ref1 = np.array(((-1, -1),
                                    (0,  1)))
        # FB NRTZ 0 delay tdac in short list form
        self.ABCDc_ref2 = np.array(((0, 0, 1, -1),
                                    (1, 0, 0, -1.5),
                                    (0, 1, 0, 0)), dtype=np.float64)
        self.tdac2_ref2 = np.array(((-1, -1),
                                    (0,  1)))
        # FB multi-timing DAC
        self.ntf3 = (np.array([1., 1., 1]), np.array([0., 0., 0]), 1)
        self.tdac3 = [[1, 2], [1, 2], [[0.5, 1], [1, 1.5]], []]
        self.ABCDc_ref3 = np.array(((0., 0., 0., 1., -1., 0., 0., 0.),
                                    (1., 0., 0., 0., 0., -3., 0., 0.),
                                    (0., 1., 0., 0., 0., 0., -6., -2.6667),
                                    (0., 0., 1., 0., 0., 0., 0., 0.)))
        self.tdac2_ref3 = np.array(((-1., -1.),
                                    (1., 2.),
                                    (1., 2.),
                                    (0.5, 1.),
                                    (1., 1.5)))
        # test for FF
        self.ABCDc_ref4 = np.array([[0., 0., 1., -1.],
                                    [1., 0., 0.,  0.],
                                    [ 1.5, 1., 0., 0.]])
        self.tdac2_ref4 = np.array([[-1., -1.], [ 0., 1.]])
        # test for FF - NRZ DAC pulse delayed by .5
        self.ABCDc_ref5 = np.array([[0., 0., 1., -1.],
                                    [1., 0., 0., 0.],
                                    [2., 1., 0., -0.8750]])
        self.tdac2_ref5 = np.array([[-1., -1.], [ 0.5, 1.5]])

    def test_realizeNTF_ct_1(self):
        """Test function for realizeNTF_ct() 1/17"""
        ABCDc, tdac2 = ds.realizeNTF_ct(self.ntf, 'FB')
        self.assertTrue(np.allclose(ABCDc, self.ABCDc_ref1, atol=1e-8,
                                    rtol=1e-5))
        self.assertTrue(np.allclose(tdac2, self.tdac2_ref1, atol=1e-8,
                                    rtol=1e-5))

    def test_realizeNTF_ct_2(self):
        """Test function for realizeNTF_ct() 2/17"""
        ABCDc, tdac2 = ds.realizeNTF_ct(self.ntf, 'FB', tdac=[0, 1])
        self.assertTrue(np.allclose(ABCDc, self.ABCDc_ref2, atol=1e-8,
                                    rtol=1e-5))
        self.assertTrue(np.allclose(tdac2, self.tdac2_ref2, atol=1e-8,
                                    rtol=1e-5))

    def test_realizeNTF_ct_3(self):
        """Test function for realizeNTF_ct() 3/17"""
        ABCDc, tdac2 = ds.realizeNTF_ct(self.ntf3, 'FB', self.tdac3)
        self.assertTrue(np.allclose(ABCDc, self.ABCDc_ref3, atol=1e-8,
                                    rtol=1e-4))
        self.assertTrue(np.allclose(tdac2, self.tdac2_ref3, atol=1e-8,
                                    rtol=1e-4))

    def test_realizeNTF_ct_4(self):
        """Test function for realizeNTF_ct() 4/17"""
        ABCDc, tdac2 = ds.realizeNTF_ct(self.ntf, 'FF')
        self.assertTrue(np.allclose(ABCDc, self.ABCDc_ref4, atol=1e-8,
                                    rtol=1e-4))
        self.assertTrue(np.allclose(tdac2, self.tdac2_ref4, atol=1e-8,
                                    rtol=1e-4))

    def test_realizeNTF_ct_5(self):
        """Test function for realizeNTF_ct() 5/17"""
        ABCDc, tdac2 = ds.realizeNTF_ct(self.ntf, 'FF', tdac=[.5, 1.5])
        self.assertTrue(np.allclose(ABCDc, self.ABCDc_ref5, atol=1e-8,
                                    rtol=1e-4))
        self.assertTrue(np.allclose(tdac2, self.tdac2_ref5, atol=1e-8,
                                    rtol=1e-4))

    #@raises(ValueError)
    def test_realizeNTF_ct_6(self):
        """Test function for realizeNTF_ct() 6/17"""
        with self.assertRaises(ValueError):
            ABCDc, tdac2 = ds.realizeNTF_ct(self.ntf, 'DUMMY', tdac=[.5, 1.5])

    #@raises(ValueError)
    def test_realizeNTF_ct_7(self):
        """Test function for realizeNTF_ct() 7/17"""
        with self.assertRaises(ValueError):
            ABCDc, tdac2 = ds.realizeNTF_ct(self.ntf, 'FF', tdac=[.5, 1.5, 3.])

    #@raises(ValueError)
    def test_realizeNTF_ct_8(self):
        """Test function for realizeNTF_ct() 8/17"""
        tdac= [[-1, -1], [.5, 1.5], [.5, .8], [0.1, 2.]]
        with self.assertRaises(ValueError):
            ABCDc, tdac2 = ds.realizeNTF_ct(self.ntf3, 'FB', tdac)

    #@raises(ValueError)
    def test_realizeNTF_ct_9(self):
        """Test function for realizeNTF_ct() 9/17"""
        with self.assertRaises(ValueError):
            ABCDc, tdac2 = ds.realizeNTF_ct(self.ntf3, 'FF', self.tdac3)

    def test_realizeNTF_ct_10(self):
        """Test function for realizeNTF_ct() 10/17"""
        ABCDc, tdac2 = ds.realizeNTF_ct(self.ntf, 'FB', method='NTF')
        self.assertTrue(np.allclose(ABCDc, self.ABCDc_ref1, atol=1e-8,
                                    rtol=1e-5))
        self.assertTrue(np.allclose(tdac2, self.tdac2_ref1, atol=1e-8,
                                    rtol=1e-5))

    def test_realizeNTF_ct_11(self):
        """Test function for realizeNTF_ct() 11/17"""
        ABCDc, tdac2 = ds.realizeNTF_ct(self.ntf, 'FB', tdac=[0, 1], method='NTF')
        self.assertTrue(np.allclose(ABCDc, self.ABCDc_ref2, atol=1e-8,
                                    rtol=1e-5))
        self.assertTrue(np.allclose(tdac2, self.tdac2_ref2, atol=1e-8,
                                    rtol=1e-5))

    def test_realizeNTF_ct_12(self):
        """Test function for realizeNTF_ct() 12/17"""
        ABCDc, tdac2 = ds.realizeNTF_ct(self.ntf3, 'FB', self.tdac3, method='NTF')
        self.assertTrue(np.allclose(ABCDc, self.ABCDc_ref3, atol=1e-8,
                                    rtol=1e-4))
        self.assertTrue(np.allclose(tdac2, self.tdac2_ref3, atol=1e-8,
                                    rtol=1e-4))

    def test_realizeNTF_ct_13(self):
        """Test function for realizeNTF_ct() 13/17"""
        ABCDc, tdac2 = ds.realizeNTF_ct(self.ntf, 'FF', method='NTF')
        self.assertTrue(np.allclose(ABCDc, self.ABCDc_ref4, atol=1e-8,
                                    rtol=1e-4))
        self.assertTrue(np.allclose(tdac2, self.tdac2_ref4, atol=1e-8,
                                    rtol=1e-4))

    def test_realizeNTF_ct_14(self):
        """Test function for realizeNTF_ct() 14/17"""
        ABCDc, tdac2 = ds.realizeNTF_ct(self.ntf, 'FF', tdac=[.5, 1.5],
                                        method='NTF')
        self.assertTrue(np.allclose(ABCDc, self.ABCDc_ref5, atol=1e-8,
                                    rtol=1e-4))
        self.assertTrue(np.allclose(tdac2, self.tdac2_ref5, atol=1e-8,
                                    rtol=1e-4))

    #@raises(ValueError)
    def test_realizeNTF_ct_15(self):
        """Test function for realizeNTF_ct() 15/17"""
        with self.assertRaises(ValueError):
            ABCDc, tdac2 = ds.realizeNTF_ct(self.ntf3, 'FB', method='DUMMY')

    def test_realizeNTF_ct_16(self):
        """Test function for realizeNTF_ct() 16/17"""
        # The FF form WITH excess loop delay. Every case above is 'FB', and
        # 'FF' with a delayed tdac used to raise ValueError from hstacking a
        # 2-D [[0]] onto a 1-D array when n_extra > 0.
        #
        # Reference generated with MATLAB R2024b and the delta sigma toolbox:
        #   [ABCDc, tdac2] = realizeNTF_ct(synthesizeNTF(4,256,0), 'FF', [0 1]+1)
        ntf = ds.synthesizeNTF(4, 256, 0)
        ABCDc, tdac2 = ds.realizeNTF_ct(ntf, 'FF', np.array([0., 1.]) + 1.)
        ABCDc_ref = np.array([
            [0., 0., 0., 0., 1.00000000000011, -1., 0.],
            [1., 0., 0., 0., 0., 0., 0.],
            [0., 1., 0., 0., 0., 0., 0.],
            [0., 0., 1., 0., 0., 0., 0.],
            [0.949522593871531, 0.308027105555057, 0.0616391848072525,
             0.00614178385615425, 0., 3.978656076083e-15,
             -0.805526330901194]])
        tdac2_ref = np.array([[-1., -1.], [1., 2.], [0.5, 1.5]])
        self.assertTrue(np.allclose(ABCDc, ABCDc_ref, atol=1e-8, rtol=1e-5))
        self.assertTrue(np.allclose(tdac2, tdac2_ref, atol=1e-8, rtol=1e-5))

    def test_realizeNTF_ct_17(self):
        """Test function for realizeNTF_ct() 17/17"""
        # The FB form with two or more direct terms, a whole 2 Ts or a
        # fractional delay above 1 Ts. It used to raise ValueError from
        # hstacking [[0]] onto a column of direct coefficients.
        #
        # Behavioural rather than pinned to MATLAB: MATLAB R2024b with the
        # delta sigma toolbox 2020.0 returns the two extra direct columns at
        # [2 3] in reverse order against its own tdac2 rows, so its loop
        # misses L1 by 0.31 while this one has to match it. The check sums
        # the sampled pulse response of every DAC column, state path plus
        # direct term, and compares it with the target loop filter impulse
        # response.
        from scipy.linalg import expm
        ntf = ds.synthesizeNTF(4, 256, 0)
        nimp = 20
        target = np.ravel(ds.impL1(ntf, nimp - 1))
        for tdac in ([2., 3.], [1.12, 2.12]):
            ABCDc, tdac2 = ds.realizeNTF_ct(ntf, 'FB', tdac)
            order = ABCDc.shape[0] - 1
            self.assertEqual(ABCDc.shape[1], order + tdac2.shape[0])
            A = ABCDc[:order, :order]
            C = ABCDc[order, :order]
            y = np.zeros(nimp)
            for j in range(1, tdac2.shape[0]):
                b = ABCDc[:order, order + j]
                d = ABCDc[order, order + j]
                t0, t1 = tdac2[j]
                M = np.zeros((order + 1, order + 1))
                M[:order, :order] = A
                M[:order, order] = b
                for k in range(nimp):
                    xs = (expm(M * max(k - t0, 0.))[:order, order]
                          - expm(M * max(k - t1, 0.))[:order, order])
                    y[k] += C.dot(xs) + (d if t0 <= k < t1 else 0.)
            # The DAC columns carry the loop's sign, so the sum is L1 itself.
            self.assertTrue(np.allclose(y, target, atol=1e-8),
                            'tdac %s: max err %.2e'
                            % (tdac, np.abs(y - target).max()))
