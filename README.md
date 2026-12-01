python-deltasigma
=================

## Notes

This fork is maintained by **Michael Köfinger** as the base for xtdelsig, an extension for continuous-time and discrete-time delta-sigma design built on top of it.

Lineage:

- forked from **Hanspeter Schmid**'s [hanspi42/python-deltasigma](https://github.com/hanspi42/python-deltasigma), which kept the toolbox running on numpy 2,
- which bases on the updates by **Yuki Fukuda** (`Y-F-Acoustics/python-deltasigma`, 352 commits, version 0.2.7). Yuki Fukuda has since deleted their account, so that repository is gone,
- which forked the original [ggventurini/python-deltasigma](https://github.com/ggventurini/python-deltasigma) by **Giuseppe Venturini**, no longer maintained.

## Changes in this fork

Where MATLAB has a counterpart, the fixes are pinned to MATLAB R2024b with the delta sigma toolbox 2020.0, the version shipped under `delsig/`. Each fix has a test that fails without it.

### New function

- `realizeQNTF_ct(ntf, form='FB', tdac=(0, 1), ordering=None, ABCDc=None, method='LOOP')`: realizes a quadrature NTF with a continuous-time loop filter. The toolbox has `realizeQNTF` (discrete time) and `realizeNTF_ct` (real NTF only) but nothing for this case. It takes `realizeNTF_ct`'s arguments and supports `'FB'` and `'FF'`, single and multi-timing DACs, and methods `'LOOP'` and `'NTF'`. Each NTF zero becomes one complex integrator with its pole at s = log(z). A lowpass NTF gives `realizeNTF_ct`'s result exactly. MATLAB has no counterpart, so the tests are behavioural: the sampled loop response matches the target to 1e-7 against an independent Runge-Kutta reference, and the loop maps back to its NTF through `mapCtoD`.

### Fixes

- `realizeNTF_ct` `'FF'` with excess loop delay raised a `ValueError` on numpy 2. It now matches MATLAB to 1.1e-13.
- `realizeNTF_ct` `'FB'` raised a `ValueError` whenever the DAC timing needs two or more direct terms, for example `[2 3]` or a fractional delay above 1. MATLAB 2020.0 itself returns the two direct columns at `[2 3]` in reverse order, so the test checks the sampled loop response instead.
- `mapCtoD` used a scalar `and` where `mapCtoD.m` has an elementwise `&`, so it raised as soon as a design had more than one DAC timing.
- `mapCtoD` formed an elementwise product in `_B2formula` where `mapCtoD.m` has a matrix product. Delayed DAC columns of leaky and complex integrators came out wrong. Pure integrator chains were not affected.
- `mapCtoD` with a direct DAC on a late pulse, for example `[1 2]`, tiled the B column into every extra state, or raised a broadcast error. It now follows `mapCtoD.m`.
- `realizeQNTF` `'PFF'` reversed C, so it realized a different modulator: the NTF was 16.7 dB off on an order 4 example. Now 0.0000 dB.
- `calculateTF` passed a format argument where `warnings.warn` expects a category, so its delay-free loop warning raised a `TypeError` instead.
- `simulateQSNR` set its default tone frequency only when the amplitudes were defaulted too, so amplitudes without a frequency raised a `TypeError`.
- `peakSNR` ports `peakSNR.m` of delsig 2020.0 instead of an older fit of `a*x + b/(x - c)` to the top of the curve. It drops infinite points and SNR below 3 dB, draws a slope 1 line through the median of `snr - amp`, drops points more than 6 dB from it and repeats until none are dropped. The largest remaining amplitude is the peak, and the peak SNR is read off the line there. On the quadrature PFB example it now gives MATLAB's 84.97 dB at 0 dBFS, the old fit gave 84.61 dB at -0.26 dBFS. It returns floats, not 1x1 arrays.
- `np.is_scalar` (never existed) replaced by `np.isscalar` in `_is_A_B_C_D`.
- Tests: `np.float_`, removed in numpy 2.0, replaced by `np.float64`.

### simulateDSM speed

Both Cython backends of `simulateDSM` failed to load, so every simulation ran the pure Python loop at about 8e4 samples/s. `setup.py` now builds them at install: `_simulateDSM_scipy_blas` takes `dgemv` and `dcopy` from `scipy.linalg.cython_blas`, and `_simulateDSM_cblas` links libcblas. The extensions are optional, so a failed C build only warns and `simulateDSM` falls back to Python. Measured 5e6 to 8e6 samples/s, with bits identical to the Python loop on 1-bit, 9-level and two-quantizer loops. This also fixes the second quantizer of the CBLAS backend, which read `nlev` with the wrong integer width. Complex inputs stay on the Python path, since the compiled backends are real only.

### Install

From a checkout:

    pip install .

This pulls current numpy, scipy and matplotlib and needs a C compiler for the backends. Tested with Python 3.11, numpy 2.4.6, scipy 1.17.1 and matplotlib 3.11.2. `pip install deltasigma` still installs the original 0.2 from PyPI, without these changes. `requirements.txt` is the old upstream pin and is not used by `setup.py`.

### Test status

`pytest --pyargs deltasigma`: 251 passed, 2 failed. Both failures are inherited from upstream and come from newer numpy and matplotlib: `test_bquantize` and `test_changeFig`.

## Notes from Hanspeter Schmid's fork

Kept as written there, with updates where this fork changed the facts.

This forked repository is maintained by **Hanspeter Schmid** and bases on updates
done by **Yuki Fukuda**.

If you want to visit the original repository,  [ggventurini/python-deltasigma](https://github.com/ggventurini/python-deltasigma).  

The original repository is not maintained anymore, and Yuki Fukuda have deleted
their user account.

The purpose of this repository is, for now, simply to keep the toolbox running
with newer versions of numpy.  The following has been done:

- New example file `dsdemo_idletones.ipynb`,
- BLAS support disabled; C code can presently not be run anymore. **Update:** this fork builds the `simulateDSM` backends at install again, see above.
- removed step2 from scipy (not supported anymore); replaced by the faster step,
- Many small changes to correct re-named functions in numpy,
- Some changes to improve the python code.

`pip install` does not work anymore. **Update:** `pip install .` works again in this fork, see Install above.

--- Original README.md ---

A port of the **MATLAB Delta Sigma Toolbox** based on free software and very little sleep

The **python-deltasigma** is a Python package to *synthesize, simulate, scale
and map to implementable topologies* **delta sigma modulators**.

It aims to provide **a 1:1 Python port** of Richard Schreier's ***excellent***
**[MATLAB Delta Sigma Toolbox](http://www.mathworks.com/matlabcentral/fileexchange/19-delta-sigma-toolbox)**,
the *de facto* standard tool for high-level delta sigma simulation, upon which
it is very heavily based.

***

**Homepage:** [python-deltasigma.io](http://python-deltasigma.io)

**Documentation:** [docs.python-deltasigma.io](http://docs.python-deltasigma.io)

**Original Latest version:** [0.2](https://pypi.python.org/pypi/deltasigma/)

**Forked Latest version:** [0.2.7](https://github.com/Y-F-Acoustics/python-deltasigma)

[![Python Package using Conda](https://github.com/Y-F-Acoustics/python-deltasigma/actions/workflows/python-package-conda.yml/badge.svg)](https://github.com/Y-F-Acoustics/python-deltasigma/actions/workflows/python-package-conda.yml)
[![Python package](https://github.com/Y-F-Acoustics/python-deltasigma/actions/workflows/python-package.yml/badge.svg)](https://github.com/Y-F-Acoustics/python-deltasigma/actions/workflows/python-package.yml)
[![Build Status](https://travis-ci.org/Y-F-Acoustics/python-deltasigma.svg?branch=master)](https://travis-ci.org/Y-F-Acoustics/python-deltasigma)
[![Coverage Status](https://coveralls.io/repos/github/Y-F-Acoustics/python-deltasigma/badge.svg?branch=master)](https://coveralls.io/github/Y-F-Acoustics/python-deltasigma?branch=master)
[![BSD 2 clause license](http://img.shields.io/badge/license-BSD-brightgreen.png)](https://raw.githubusercontent.com/ggventurini/python-deltasigma/master/LICENSE)


***

## Status

The fundamental functionality is available and working.

Secondary features such as "native" quadrature modulator support,
PIS calculation or ESL are still work in progress. A list of functions
and files is included in [files.csv](https://github.com/ggventurini/python-deltasigma/blob/master/files.csv),
updated with the current status.

Further functionality is expected to be completed in the next versions
according to
[the ROADMAP](https://github.com/ggventurini/python-deltasigma/blob/master/ROADMAP.md).

## Install

`python-deltasigma` runs on Linux, Mac OS X and Windows.

Installing requires **Python 3.7+**, **numpy**(<= 1.20.3), **scipy**
(<= 1.7.1) and **matplotlib**.  

Strongly recommended: **Cython** - for significantly faster delta sigma modulator simulations. 

They are packaged by virtually all
the major Linux distributions.

I do not run Windows, so I can't really provide more info (sorry), except
that people tell me they manage to have a working setup.

When the dependencies are satisfied, run:

    pip install deltasigma

to install the latest [original stable version](https://github.com/ggventurini/python-deltasigma) from the [Python
Package Index (PYPI)](http://pypi.python.org), or:

    python setup.py install

if you're installing a development version from Git.

### Extras

Install the **[sphinx](http://sphinx-doc.org/)** package to build the
documentation yourself.

The test suite requires
**[setuptools](https://pypi.python.org/pypi/setuptools)**,
used to access the reference function outputs.

Testing can be automated with
**[nose](https://pypi.python.org/pypi/nose/)**, issuing:

    nosetests -v deltasigma

## Documentation


In addition to the notebooks found in the `examples/` directory,
ported from the MATLAB Delta Sigma toolbox:

1. You can find the included
   [package documentation online](http://python-deltasigma.readthedocs.org/en/latest/).

2. The original MATLAB Toolbox provides in-depth documentation, which
   is very useful to understand what the toolbox is capable of. See
   [DSToolbox.pdf](https://github.com/ggventurini/python-deltasigma/blob/master/delsig/DSToolbox.pdf?raw=true)
   and [OnePageStory.pdf](https://github.com/ggventurini/python-deltasigma/blob/master/delsig/OnePageStory.pdf?raw=true)
   (*PDF warning*).

3. The book:

    Richard Schreier, Gabor C. Temes, *Understanding Delta-Sigma Data Converters*,
    ISBN: 978-0-471-46585-0, November 2004, Wiley-IEEE Press

    is probably *the most authoritative resource on the topic*. Chapter 8-9 show
    how to use the MATLAB toolkit and the observations apply also to this Python
    port. Links
    [on amazon](http://www.amazon.com/Understanding-Delta-Sigma-Converters-Richard-Schreier/dp/0471465852),
    [on the Wiley-IEEE press](http://eu.wiley.com/WileyCDA/WileyTitle/productCd-0471465852,miniSiteCd-IEEE2.html).

    *I am not affiliated with neither the sellers nor the authors.*

## How to contribute

I write this software in my free time, this is not funded research.

If you find this package useful, you are welcome to freely contribute
to its development in one of the following ways.

### Send a pull request my way

Pull requests are most gladly received!

There are only a few *guidelines*, which can be overridden every time
it is reasonable to do so:

* Please try to follow `PEP8`.

* Try to keep the functions signature identical. Parameters with
  `NaN`/`[]` as default values have their default value replaced with
  `None`.

* If a function has a varible number of return values, its Python port
  should implement the maximum number of return values.

### Support python-deltasigma with a donation

*I do not want your money.* I develop this software because I enjoy it and
because I use it myself.

If you wish to support the development of `python-deltasigma` and you wish
to contribute monetarily, ***please donate to cancer research instead:***

* **[Association for International Cancer Research *(eng)*](http://www.aicr.org.uk/donate.aspx)**,
  or
* **[Fond. IRCCS Istituto Nazionale dei Tumori *(it)*](http://www.istitutotumori.mi.it/modules.php?name=Content&pa=showpage&pid=24)**.

Consider [sending me a mail](http://tinymailto.com/5310) afterwards, ***it
makes for great motivation!***


## Licensing and copyright notice

All original MATLAB code is Copyright (c) 2009, Richard Schreier.
See the LICENSE file for the licensing terms.

The Python code here provided is a derivative work from the above toolkit and
subject to the same license terms.

This package contains some source code from `pydsm`, also based on the same
MATLAB toolbox. The `pydsm` package is copyright (c) 2012, Sergio Callegari.

When not otherwise specified, the Python code is Copyright 2013, Giuseppe
Venturini and the python-deltasigma contributors.

MATLAB is a registered trademark of The MathWorks, Inc.
