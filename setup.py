#!/usr/bin/env python

import os
from setuptools import Extension, setup, find_packages
__version__ = "0.2.6"

def read(fname):
    try:
        with open(os.path.join(os.path.dirname(__file__), fname)) as fp:
            return fp.read()
    except IOError:
        return ""

# The simulateDSM backends, built at install. optional=True turns a failed C
# build (no cblas.h or libcblas) into a warning, simulateDSM then falls back.
# cythonize drops optional, so it is set again on what cythonize returns.
try:
    import numpy
    from Cython.Build import cythonize
    ext_modules = cythonize([
        Extension('deltasigma._simulateDSM_scipy_blas',
                  ['deltasigma/_simulateDSM_scipy_blas.pyx'],
                  include_dirs=[numpy.get_include()], optional=True),
        Extension('deltasigma._simulateDSM_cblas',
                  ['deltasigma/_simulateDSM_cblas.pyx'],
                  include_dirs=[numpy.get_include()], libraries=['cblas'],
                  optional=True),
    ], language_level=3)
    for ext in ext_modules:
        ext.optional = True
except ImportError:
    ext_modules = []

setup(
    name='deltasigma',
    ext_modules=ext_modules,
    version=__version__,
    packages=find_packages(exclude=['beta']),
    package_data={
      'deltasigma': ['tests/test_data/*.mat', 'tests/test_data/*.txt']
    },
    install_requires=['numpy', 'scipy', 'matplotlib>=3.0.0'],
    zip_safe=False,
    include_package_data=True,
    author="Giuseppe Venturini and others",
    author_email="giuseppe.g.venturini@ieee.org",
    description="a Python package to synthesize, simulate, scale and map " + \
                "to implementable topologies delta sigma modulators.",
    long_description=''.join([read('pypi_description.rst'), '\n\n',
                              read('CHANGES.rst')]),
    license="BSD",
    keywords="delta sigma modulator simulator",
    url="http://github.com/ggventurini/python-deltasigma",
    test_suite = "deltasigma.tests",
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: BSD License",
        "Operating System :: POSIX",
        "Operating System :: POSIX :: Linux",
        "Operating System :: Microsoft :: Windows",
        "Operating System :: MacOS",
        "Natural Language :: English",
        "Programming Language :: Python :: 3 :: Only",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
    ]
)

