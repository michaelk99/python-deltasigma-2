# -*- coding: utf-8 -*-
# _realizeQNTF_ct.py
# Module providing the realizeQNTF_ct function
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

"""Module providing the realizeQNTF_ct() function
"""

from __future__ import division, print_function

from warnings import warn

import numpy as np
import numpy.linalg as linalg
from scipy.linalg import expm
from scipy.signal import lfilter, ss2zpk

from ._evalTFP import evalTFP
from ._impL1 import impL1
from ._padb import padb
from ._utils import _get_zpk, carray, eps


def _pulse_response(Ac, Bc, Cc, Dc, tp, n_imp):
    """Sampled pulse response of a complex CT system, one pulse per input.

    Returns y[k, j, i], the output j at t = k, k = 0 .. n_imp, for a unit
    rectangular pulse on input i over tp[i] = [t0, t1]. The state part uses
    the exact integral of the matrix exponential, so a complex or singular
    Ac is fine. A direct term counts on [t0, t1), which is what pulse()
    gives through its step responses.
    """
    nx = Ac.shape[0]
    nin = Bc.shape[1]
    nout = Cc.shape[0]
    y = np.zeros((n_imp + 1, nout, nin), dtype=complex)
    M = np.zeros((nx + 1, nx + 1), dtype=complex)
    M[:nx, :nx] = Ac
    for i in range(nin):
        t0, t1 = tp[i]
        M[:nx, nx] = Bc[:, i]
        for k in range(n_imp + 1):
            x = (expm(M * max(k - t0, 0.))[:nx, nx]
                 - expm(M * max(k - t1, 0.))[:nx, nx])
            on = 1. if t0 <= k < t1 else 0.
            y[k, :, i] = np.dot(Cc, x) + Dc[:, i] * on
    return y


def realizeQNTF_ct(ntf, form='FB', tdac=(0, 1), ordering=None, ABCDc=None,
                   method='LOOP'):
    """Realize a quadrature NTF with a continuous-time loop filter.

    The quadrature counterpart of :func:`realizeNTF_ct`, with the same
    arguments, timing conventions and fit. Each NTF zero becomes one complex
    integrator whose pole sits at ``s = log(z)``, so a zero at ``exp(j*theta)``
    gives a pole at ``j*theta``. In a circuit that is the I/Q cross coupling of
    a quadrature integrator. The DAC and feedforward coefficients come out
    complex.

    A lowpass NTF with every zero at ``z = 1`` builds the same integrator
    chain as :func:`realizeNTF_ct` and gives its result exactly. Real
    resonator pairs, and the ``bp`` argument that selects them, have no
    meaning here, since every section is first order.

    **Parameters:**

    ntf : object
        A noise transfer function (NTF), complex, as from
        :func:`synthesizeQNTF`.

    form : str, optional
        A string specifying the topology of the loop filter.

         * 'FB': Feedback form,
         * 'FF': Feedforward form

        For the FB structure, the elements of ``Bc`` are calculated
        so that the sampled pulse response matches the L1 impulse
        response.  For the FF structure, ``Cc`` is calculated.

    tdac : sequence, optional
        The timing for the feedback DAC(s), as in :func:`realizeNTF_ct`. If
        ``tdac[0] >= 1``, direct feedback terms are added to the quantizer.
        A list of timings, one entry per integrator plus one for the
        quantizer, is accepted for the FB form.

    ordering : sequence, optional
        A vector specifying which NTF zero to use in each integrator.
        Default is the order of the zeros in the NTF.

    ABCDc : ndarray, optional
        The loop filter structure, in state-space form, real or complex.
        If this argument is omitted, ABCDc is constructed according
        to "form."

    method : str, optional
        ``'LOOP'`` (default) matches the DT and CT loop responses,
        ``'NTF'`` matches the NTF responses, as in :func:`realizeNTF_ct`.

    **Returns:**

    ABCDc : ndarray
        A state-space description of the CT loop filter. Complex unless
        every entry is real.

    tdac2 : ndarray
        A matrix with the DAC timings, including ones
        that were automatically added.

    **Example:**

    Realize a fourth order quadrature NTF centred on fs/16, with one sample
    of excess loop delay::

        from deltasigma import *
        ntf = synthesizeQNTF(4, 32, 1./16)
        ABCDc, tdac2 = realizeQNTF_ct(ntf, 'FB', [1, 2])

    """
    ntf_z, ntf_p, _ = _get_zpk(ntf)
    ntf_z = carray(ntf_z).astype(complex)
    ntf_p = carray(ntf_p).astype(complex)
    order = max(ntf_p.shape)
    # compensate for limited accuracy of zero calculation
    ntf_z[np.abs(ntf_z - 1) < eps**(1./(1. + order))] = 1.
    method = method.upper()
    if method not in ('LOOP', 'NTF'):
        raise ValueError('Unimplemented matching method %s.' % method)
    if form not in ('FB', 'FF'):
        raise ValueError('Sorry, no code for form "%s".' % form)
    # check if multiple timings mode
    if (type(tdac) == list or type(tdac) == tuple) and len(tdac) and \
       (type(tdac[0]) == list or type(tdac[0]) == tuple):
        if len(tdac) != order + 1:
            raise ValueError('For multi-timing tdac, len(tdac) '
                             'must be order+1.')
        if form != 'FB':
            raise ValueError("Currently only supporting form='FB' "
                             'for multi-timing tdac')
        multi_timing = True
    else:  # single timing
        tdac = carray(tdac)
        if np.prod(tdac.shape) != 2:
            raise ValueError('For single-timing tdac, len(tdac) must be 2.')
        tdac = tdac.reshape((2,))
        multi_timing = False
    if ordering is None:
        ordering = np.arange(order)
    if not multi_timing:
        # Need direct terms for every interval of memory in the DAC
        n_direct = int(np.ceil(tdac[1])) - 1
        if tdac[0] > 0 and tdac[0] < 1 and tdac[1] > 1 and tdac[1] < 2:
            n_extra = n_direct - 1  # tdac pulse spans a sample point
        else:
            n_extra = n_direct
        tdac2 = np.vstack(
            (np.array((-1, -1)),
             np.array(tdac).reshape((1, 2)),
             0.5*np.dot(np.ones((n_extra, 1)), np.array([[-1, 1]]))
             + np.cumsum(np.ones((n_extra, 2)), 0) + (n_direct - n_extra)))
    else:
        n_direct = 0
        n_extra = 0
    if ABCDc is None:
        # One complex integrator per zero, a chain from the first to the
        # output row.
        ABCDc = np.zeros((order + 1, order + 2), dtype=complex)
        for i in range(order):
            ABCDc[i, i] = np.log(ntf_z[ordering[i]])
            ABCDc[i + 1, i] = 1
        ABCDc[0, order] = 1
        ABCDc[0, order + 1] = -1
    else:
        ABCDc = np.array(ABCDc, dtype=complex)
    Ac = ABCDc[:order, :order]
    if form == 'FB':
        Cc = ABCDc[order, :order].reshape((1, -1))
        if not multi_timing:
            Bc = np.hstack((np.eye(order), np.zeros((order, 1))))
            Dc = np.hstack((np.zeros((1, order)), np.array([[1]])))
            tp = np.tile(np.array(tdac).reshape((1, 2)), (order + 1, 1))
        else:  # Assemble tdac2, Bc and Dc
            tdac2 = [[-1, -1]]
            bcols = []
            dcols = []
            Bci = np.hstack((np.eye(order), np.zeros((order, 1))))
            Dci = np.hstack((np.zeros((1, order)), np.array([[1]])))
            for i in range(len(tdac)):
                tdi = tdac[i]
                if (type(tdi) in (tuple, list)) and len(tdi) and \
                   (type(tdi[0]) in (list, tuple)):
                    timings = tdi
                elif len(tdi):
                    timings = [tdi]
                else:
                    timings = []
                for tdj in timings:
                    tdac2.append(list(tdj))
                    bcols.append(Bci[:, i])
                    dcols.append(Dci[:, i])
            tdac2 = np.array(tdac2, dtype=float)
            Bc = np.array(bcols).T
            Dc = np.array(dcols).T.reshape((1, -1))
            tp = tdac2[1:, :]
    else:  # FF
        Cc = np.vstack((np.eye(order), np.zeros((1, order))))
        Bc = np.vstack((np.array([[-1]]), np.zeros((order - 1, 1))))
        Dc = np.vstack((np.zeros((order, 1)), np.array([[1]])))
        tp = np.array(tdac).reshape((1, 2))

    n_imp = int(np.ceil(2*order + np.max(tdac2[:, 1]) + 1))
    if method == 'LOOP':
        # Sample the L1 impulse response
        y = np.ravel(impL1(ntf, n_imp)).astype(complex)
    else:
        # Sample the NTF impulse response. lfilter takes complex
        # coefficients, which a quadrature NTF has.
        z, p, k = _get_zpk(ntf)
        d = np.zeros(n_imp + 1)
        d[0] = 1.
        y = lfilter(k * np.poly(z), np.poly(p), d).astype(complex)

    yy = _pulse_response(Ac, Bc.astype(complex), Cc.astype(complex),
                         Dc.astype(complex), tp, n_imp)
    if form == 'FB':
        yy = yy[:, 0, :]
    else:
        yy = yy[:, :, 0]
    # Endow yy with n_extra extra impulses.
    # These will need to be implemented with n_extra extra DACs.
    if n_extra > 0:
        y_right = padb(np.vstack((np.zeros((1, n_direct)),
                                  np.eye(n_direct))),
                       n_imp + 1)
        # Replace the last column in yy with an ordered set of impulses
        if n_direct > n_extra:
            yy = np.hstack((yy, y_right[:, 1:]))
        else:
            yy = np.hstack((yy[:, :-1], y_right))
    if method == 'NTF':
        # convolve CT loop response and NTF response
        yy = np.column_stack([np.convolve(yy[:, i], y)[:-n_imp]
                              for i in range(yy.shape[1])])
        e1 = np.zeros(y.shape)
        e1[0] = 1.
        y = y - e1
    # Solve for the coefficients
    x = linalg.lstsq(yy, y, rcond=None)[0]
    if linalg.norm(np.dot(yy, x) - y) > 0.0001:
        warn('Pulse response fit is poor.')
    if form == 'FB':
        if not multi_timing:
            Bc2 = np.hstack((x[:order].reshape((-1, 1)),
                             np.zeros((order, n_extra))))
            if n_extra > 0:
                Dc2 = np.hstack((np.array([[0]]),
                                 x[order:].reshape((1, -1))))
            else:
                Dc2 = x[order:].reshape((1, -1))
        else:
            BcDc = np.vstack((Bc, Dc)).astype(complex)
            i = np.nonzero(BcDc)
            BcDc[i] = x
            Bc2 = BcDc[:-1, :]
            Dc2 = BcDc[-1, :]
    else:  # FF
        Bc2 = np.hstack((Bc, np.zeros((order, n_extra))))
        Cc = x[:order].reshape((1, -1))
        if n_extra > 0:
            Dc2 = np.hstack((np.array([[0]]), x[order:].reshape((1, -1))))
        else:
            Dc2 = x[order:].reshape((1, -1))
    Dc1 = np.zeros((1, 1))
    Dc = np.hstack((Dc1, np.atleast_2d(Dc2)))
    Bc1 = np.vstack((np.ones((1, 1)), np.zeros((order - 1, 1))))
    Bc = np.hstack((Bc1, Bc2))
    # Scale Bc1 for unity STF magnitude at f0, as realizeNTF_ct does
    fz = np.angle(ntf_z)/(2*np.pi)
    f1 = fz[0]
    ibz = np.abs(fz - f1) <= np.abs(fz + f1)
    fz = fz[ibz]
    f0 = np.mean(fz)
    if np.min(np.abs(fz)) < 3*np.min(np.abs(fz - f0)):
        f0 = 0
    if f0 == 0:
        Bc[:, 0] = np.dot(Bc[:, 0],
                          np.abs(np.dot(Bc[0, 1:],
                                        (tdac2[1:, 1] - tdac2[1:, 0]))
                                 / Bc[0, 0]))
    else:
        L0c = ss2zpk(Ac, Bc1, Cc, Dc1)
        G0 = evalTFP(L0c, ntf, f0)
        Bc[:, 0] = Bc[:, 0]/np.abs(G0)
    ABCDc = np.vstack((np.hstack((Ac, Bc)),
                       np.hstack((Cc, Dc))))
    ABCDc[np.nonzero(np.abs(ABCDc) < eps**(1./2))] = 0.
    if np.all(np.abs(ABCDc.imag) < eps**(1./2)):
        ABCDc = ABCDc.real
    return ABCDc, tdac2
