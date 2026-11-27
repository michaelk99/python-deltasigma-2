# -*- coding: utf-8 -*-
# _peakSNR.py
# Module providing peakSNR
# Copyright 2013 Giuseppe Venturini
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

"""Module providing the peakSNR function.
"""

from __future__ import division

import numpy as np


def peakSNR(snr, amp):
    """Find the SNR peak by fitting a straight line to the SNR curve.

    A line of slope 1 (1 dB of SNR per dB of input) is fitted to the SNR
    curve with the median of ``snr - amp``. Points further than 6 dB from the
    line are dropped and the fit is repeated until none are. The peak is the
    largest remaining amplitude and the line's value there. This is
    ``peakSNR.m`` of the delta sigma toolbox 2020.0.

    Infinite, NaN and below-3 dB SNR values are discarded first.

    **Parameters:**

    snr : 1D ndarray or array-like
          Signal to Noise Ratio array, expressed in decibels (dB).

    amp : 1D ndarray or array-like
          Amplitude array, expressed in decibels (dB).

    The two arrays ``snr`` and ``amp`` should have the same size.

    **Returns:**

    (peak_snr, peak_amp) : tuple
                           The peak SNR value and its corresponding amplitude,
                           expressed in dB.

    **Raises:**

    ValueError
        If the inputs are not vectors, or if no more than 3 valid points
        remain to fit.
    """
    snr = np.atleast_1d(np.asarray(snr, dtype=float))
    amp = np.atleast_1d(np.asarray(amp, dtype=float))
    for x in (snr, amp):
        if x.ndim > 1 and np.prod(x.shape) != max(x.shape):
            raise ValueError("snr and amp should be vectors (ndim=1), " +
                             "snr.shape: %s, amp.shape: %s"
                             % (snr.shape, amp.shape))
    snr = snr.ravel()
    amp = amp.ravel()
    # Delete garbage data
    keep = np.isfinite(snr) & (snr >= 3)
    snr = snr[keep]
    amp = amp[keep]
    order = np.argsort(amp, kind='stable')
    amp = amp[order]
    snr = snr[order]
    if amp.size <= 3:
        raise ValueError("peakSNR needs more than 3 valid points, got %d"
                         % amp.size)
    # Draw a 45-degree median line through the data, drop the points far
    # from it and redraw, until no point is dropped.
    while True:
        m = np.median(snr - amp)
        far = np.abs(amp - snr + m) > 6
        snr = snr[~far]
        amp = amp[~far]
        if not np.any(far) or amp.size <= 3:
            break
    peak_amp = np.max(amp)
    peak_snr = peak_amp + m
    return peak_snr, peak_amp
