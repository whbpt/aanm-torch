# Third-party notices

Parts of `aanm-torch` are translated from third-party software distributed
under the MIT License. The original copyright and permission notices are
reproduced below, as that license requires.

## ProDy

The adaptive-ANM stepping in `aanm_torch/adaptive.py` (`_step_core`, its
mode selection and convergence logic, and the `init`/`tar`/`defvec`/`c_sq`/
`rmsd` callback keys) is a line-by-line torch translation of `calcStep`,
`checkConvergence`, `calcOneWayAdaptiveANM` and
`calcAlternatingAdaptiveANM` in `prody/dynamics/adaptive.py` of ProDy
2.4.1. `aanm_torch.anm.disconnected` translates ProDy's
`checkDisconnection`.

ProDy is distributed under the MIT License:

    ProDy: A Python Package for Protein Dynamics Analysis

    Copyright (C) 2010-2014 University of Pittsburgh

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in
    all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
    THE SOFTWARE.

Upstream: https://github.com/prody/ProDy. The text above is the one shipped
in the ProDy 2.4.1 distribution
(`prody-2.4.1.dist-info/licenses/LICENSE.rst`).

These portions remain available under the MIT License from their copyright
holder. Everything else in `aanm-torch` is under MITNC-1.1 (see `LICENSE`).
