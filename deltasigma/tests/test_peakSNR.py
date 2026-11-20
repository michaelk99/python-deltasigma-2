# -*- coding: utf-8 -*-
# test_peakSNR.py
# This module provides the tests for the peakSNR function.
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

"""This module provides the test class for the peakSNR() function.
"""

import unittest
import pkg_resources

import numpy as np
import scipy.io

import deltasigma as ds

class TestPeakSNR(unittest.TestCase):
    """Test class for peakSNR()"""

    def setUp(self):
        ds._peakSNR._debug = True
        fname = pkg_resources.resource_filename(__name__, "test_data/test_peak_snr.mat")
        self.snr = scipy.io.loadmat(fname)['snr'].reshape((-1,))
        self.amp = scipy.io.loadmat(fname)['amp'].reshape((-1,))
        # delsig 2020.0 peakSNR.m on the same data, MATLAB R2024b.
        self.peak_snr, self.peak_amp = 78.297174543304308, -3

    def test_peakSNR(self):
        """Test function for peakSNR() 1/3"""
        ps, pa = ds.peakSNR(self.snr, self.amp)
        self.assertTrue(np.allclose(ps, self.peak_snr, atol=1e-8, rtol=1e-5))
        self.assertTrue(np.allclose(pa, self.peak_amp, atol=1e-8, rtol=1e-5))

    def test_peakSNR_2(self):
        """Test function for peakSNR() 2/3"""
        # A quadrature sweep whose five lowest points are Inf: the in-band
        # bins hold no noise at all there. simulateSNR(realizeQNTF(
        # synthesizeQNTF(4, 32, 1/16, -50, -10), 'PFB', 1), 32, [], 1/16, 9)
        # and peakSNR, both in MATLAB R2024b with delsig 2020.0.
        amp = np.array([-120, -110, -100, -90, -80, -70, -60, -50, -40, -30, -20, -15, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0])
        snr = np.array([np.inf, np.inf, np.inf, np.inf, np.inf, 13.136978581620189, 23.042080789168171, 32.11001796824111, 43.375762740261919, 53.179139085973134, 65.550351438079716, 70.502292482364751, 73.460835267360139, 76.241636689083037, 77.876996621141089, 78.273306466770151, 79.37292529092781, 79.572827944411529, 80.872877700061423, 82.74607301647535, 83.072281373576374, 84.848800661974408, 84.332698518150963])
        ps, pa = ds.peakSNR(snr, amp)
        self.assertAlmostEqual(float(np.squeeze(ps)), 84.972579536818898, places=8)
        self.assertAlmostEqual(float(np.squeeze(pa)), 0, places=8)

    def test_peakSNR_3(self):
        """Test function for peakSNR() 3/3"""
        # A real sweep with points below 3 dB, which peakSNR drops.
        # simulateSNR(synthesizeNTF(5, 32, 1), 32) and peakSNR, both in
        # MATLAB R2024b with delsig 2020.0.
        amp = np.array([-120, -110, -100, -90, -80, -70, -60, -50, -40, -30, -20, -15, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0])
        snr = np.array([-20.140370497991505, -14.438847986577708, -3.4931835019266986, 7.7286038032361741, 15.129451811553361, 24.248613316911101, 36.391716810376096, 45.959393574207169, 54.357679095802695, 59.277105293732397, 69.140432601411831, 73.591321630877843, 78.862234558704145, 80.836314433519505, 82.319987190278923, 82.399028112307064, 83.770000577513088, 84.967833786661515, 83.532632010668493, 84.693133961208844, -13.34958861113315, -28.84575029259755, -27.716404903744809])
        ps, pa = ds.peakSNR(snr, amp)
        self.assertAlmostEqual(float(np.squeeze(ps)), 86.584514344910076, places=8)
        self.assertAlmostEqual(float(np.squeeze(pa)), -3, places=8)
