# -*- coding: utf-8 -*-
# test_realizeQNTF_ct.py
# This module provides the tests for the realizeQNTF_ct function.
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

"""Tests for realizeQNTF_ct(), the CT realization of a quadrature NTF.

MATLAB has no counterpart, so nothing here is pinned to stored values. The
tests are behavioural: a realization is right when its sampled loop response
is the target L1, and the reference for that response is computed by
numerically integrating the CT loop filter, independently of the matrix
exponentials the function itself uses.
"""

import unittest

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import lfilter

import deltasigma as ds


def _rotate(ntf, f0):
    """A lowpass NTF moved onto f0, the usual quadrature bandpass NTF."""
    z, p, k = ntf
    r = np.exp(2j * np.pi * f0)
    return (np.asarray(z) * r, np.asarray(p) * r, k)


def _loop_response(ABCDc, tdac2, nimp, form):
    """Sampled response from the quantizer output to the quantizer input.

    Every DAC column of ABCDc is a rectangular pulse on its tdac2 window. The
    states are integrated with an adaptive Runge-Kutta solver, split at the
    pulse edges, on the real and imaginary parts as a real system of twice the
    order. A direct term counts on [t0, t1), the convention pulse() has.
    """
    ABCDc = np.asarray(ABCDc, dtype=complex)
    order = ABCDc.shape[0] - 1
    A = ABCDc[:order, :order]
    C = ABCDc[order, :order]
    Ar = np.block([[A.real, -A.imag], [A.imag, A.real]])
    y = np.zeros(nimp + 1, dtype=complex)
    for j in range(1, tdac2.shape[0]):
        b = ABCDc[:order, order + j]
        d = ABCDc[order, order + j]
        t0, t1 = tdac2[j]
        br = np.concatenate((b.real, b.imag))
        x = np.zeros(2 * order)
        xs = np.zeros((nimp + 1, 2 * order))
        edges = sorted(set([0., t0, t1, float(nimp)]))
        for a, e in zip(edges[:-1], edges[1:]):
            on = 1. if (a >= t0 and e <= t1) else 0.
            kk = [float(k) for k in range(nimp + 1) if a < k < e]
            sol = solve_ivp(lambda t, s: Ar.dot(s) + on * br, (a, e), x,
                            method='DOP853', rtol=1e-12, atol=1e-14,
                            t_eval=kk + [e])
            for k, col in zip(kk + [e], sol.y.T):
                if float(k).is_integer():
                    xs[int(k)] = col
            x = sol.y[:, -1]
        for k in range(nimp + 1):
            xc = xs[k, :order] + 1j * xs[k, order:]
            y[k] += C.dot(xc) + (d if t0 <= k < t1 else 0.)
    return y


class TestRealizeQNTF_CT(unittest.TestCase):
    """Test class for realizeQNTF_ct()"""

    def setUp(self):
        self.lp = ds.synthesizeNTF(4, 64, 0)
        self.lp3 = ds.synthesizeNTF(3, 64, 0)
        self.qntf = ds.synthesizeQNTF(4, 32, 1. / 16)
        self.rot = _rotate(ds.synthesizeNTF(2, 64, 0), 1. / 120)

    def test_lowpass_is_realizeNTF_ct(self):
        """A lowpass NTF with every zero at z = 1 gives realizeNTF_ct's loop"""
        # Both build an integrator chain there, so the two must agree exactly,
        # timing rows and input scaling included.
        for ntf in (self.lp, self.lp3):
            for form in ('FB', 'FF'):
                for tdac in ([0., 1.], [0.5, 1.5], [1., 2.], [2., 3.]):
                    ABq, t2q = ds.realizeQNTF_ct(ntf, form, tdac)
                    ABr, t2r = ds.realizeNTF_ct(ntf, form, tdac)
                    msg = '%s %s' % (form, tdac)
                    self.assertTrue(np.allclose(t2q, t2r), msg)
                    self.assertEqual(ABq.shape, ABr.shape, msg)
                    self.assertTrue(np.allclose(ABq, ABr, atol=1e-8,
                                                rtol=1e-6), msg)

    def test_quadrature_reproduces_L1(self):
        """The realized loop's sampled response is the target L1"""
        nimp = 16
        for ntf in (self.qntf, self.rot):
            target = np.ravel(ds.impL1(ntf, nimp))
            for form in ('FB', 'FF'):
                for tdac in ([0., 1.], [0.5, 1.5], [1., 2.], [2., 3.]):
                    ABCDc, tdac2 = ds.realizeQNTF_ct(ntf, form, tdac)
                    y = _loop_response(ABCDc, tdac2, nimp, form)
                    err = np.abs(y - target).max()
                    self.assertLess(err, 1e-7, '%s %s: %.2e'
                                    % (form, tdac, err))

    def test_quadrature_ntf_method(self):
        """method='NTF' realizes the same loop as method='LOOP'"""
        nimp = 16
        target = np.ravel(ds.impL1(self.qntf, nimp))
        for form in ('FB', 'FF'):
            ABCDc, tdac2 = ds.realizeQNTF_ct(self.qntf, form, [1., 2.],
                                             method='NTF')
            y = _loop_response(ABCDc, tdac2, nimp, form)
            self.assertLess(np.abs(y - target).max(), 1e-7, form)

    def test_quadrature_multi_timing(self):
        """FB with a DAC timing per integrator"""
        nimp = 16
        tdac = [[1., 2.], [1., 2.], [[0.5, 1.], [1., 1.5]], [1., 2.], []]
        ABCDc, tdac2 = ds.realizeQNTF_ct(self.qntf, 'FB', tdac)
        self.assertEqual(tdac2.shape[0], 6)
        y = _loop_response(ABCDc, tdac2, nimp, 'FB')
        target = np.ravel(ds.impL1(self.qntf, nimp))
        self.assertLess(np.abs(y - target).max(), 1e-7)

    def test_quadrature_stf_unity_at_f0(self):
        """The input column is scaled for a unit STF at the band centre"""
        f0 = 1. / 120
        ABCDc, tdac2 = ds.realizeQNTF_ct(self.rot, 'FB', [1., 2.])
        order = ABCDc.shape[0] - 1
        A = ABCDc[:order, :order]
        b = ABCDc[:order, order]
        c = ABCDc[order, :order]
        # L0 has its poles exactly on the NTF zeros at f0, so the product is
        # evaluated a hair off f0, where both factors are finite.
        s = 2j * np.pi * (f0 + 1e-5)
        L0 = c.dot(np.linalg.solve(s * np.eye(order) - A, b))
        z, p, k = self.rot
        zf = np.exp(s)
        ntf_f0 = k * np.prod(zf - z) / np.prod(zf - p)
        self.assertAlmostEqual(abs(L0 * ntf_f0), 1., places=3)

    def test_quadrature_mapCtoD_ntf(self):
        """mapCtoD of the realized loop gives back the NTF, as in dsexample2"""
        # The toolbox's own check of a CT realization: map it to DT and
        # compare the NTF calculateQTF finds with the one synthesized.
        z = np.exp(2j * np.pi * np.linspace(-0.5, 0.5, 401))
        want = ds.evalTF(self.qntf, z)
        for form in ('FB', 'FF'):
            for tdac in ([0., 1.], [0.5, 1.5], [1., 2.], [2., 3.]):
                ABCDc, tdac2 = ds.realizeQNTF_ct(self.qntf, form, tdac)
                sys_d, Gp = ds.mapCtoD(
                    ds.partitionABCD(ABCDc, tdac2.shape[0]), tdac2)
                ABCD = np.vstack((np.hstack((sys_d[0], sys_d[1])),
                                  np.hstack((sys_d[2], sys_d[3]))))
                ntf = ds.calculateQTF(ds.mapQtoR(ABCD))[0]
                err = np.abs(ds.evalTF(ntf, z) - want).max()
                self.assertLess(err, 1e-6, '%s %s: %.2e' % (form, tdac, err))

    def test_quadrature_result_is_complex(self):
        """A quadrature NTF gives a complex loop, a lowpass one a real loop"""
        ABq, _ = ds.realizeQNTF_ct(self.qntf, 'FB', [1., 2.])
        self.assertTrue(np.iscomplexobj(ABq))
        self.assertGreater(np.abs(ABq.imag).max(), 1e-3)
        ABl, _ = ds.realizeQNTF_ct(self.lp, 'FB', [1., 2.])
        self.assertFalse(np.iscomplexobj(ABl))

    def test_errors(self):
        """Bad arguments raise, as in realizeNTF_ct"""
        with self.assertRaises(ValueError):
            ds.realizeQNTF_ct(self.qntf, 'DUMMY', [1., 2.])
        with self.assertRaises(ValueError):
            ds.realizeQNTF_ct(self.qntf, 'FF', [1., 2., 3.])
        with self.assertRaises(ValueError):
            ds.realizeQNTF_ct(self.qntf, 'FF',
                              [[1., 2.], [1., 2.], [1., 2.], [1., 2.], []])
        with self.assertRaises(ValueError):
            ds.realizeQNTF_ct(self.qntf, 'FB', [1., 2.], method='FOO')


if __name__ == '__main__':
    unittest.main()
