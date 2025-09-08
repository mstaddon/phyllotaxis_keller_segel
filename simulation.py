#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 24 10:48:54 2020

@author: michaelstaddon
"""

from fipy import (CellVariable, Variable,
                  TransientTerm, DiffusionTerm, ConvectionTerm,
                  UniformNoiseVariable,
                  ImplicitSourceTerm)

import numpy as np


import pickle
import sys


def run_simulation(a0=1,
                   D=2,
                   alpha=50,
                   beta=2,
                   n0=10,
                   S=0,
                   rate=0.01,
                   radius=50,
                   cellSize=0.5,
                   duration=300,
                   dt=1,
                   record_steps=1,
                   v=0,
                   savename=None,
                   flux_bcs=False):

    mesh = Gmsh2D('''

              cellSize = %(cellSize)g;

              radius = %(radius)g;

              Point(1) = {0, 0, 0, cellSize};

              Point(2) = {-radius, 0, 0, cellSize};

              Point(3) = {0, radius, 0, cellSize};

              Point(4) = {radius, 0, 0, cellSize};

              Point(5) = {0, -radius, 0, cellSize};

              Circle(6) = {2, 1, 3};

              Circle(7) = {3, 1, 4};

              Circle(8) = {4, 1, 5};

              Circle(9) = {5, 1, 2};

              Line Loop(10) = {6, 7, 8, 9};

              Plane Surface(11) = {10};

              ''' % locals())


    with open('disc_mesh.pkl', 'rb') as f:
        mesh = pickle.load(f)

    a = CellVariable(name='a', mesh=mesh, hasOld=1)
    n = CellVariable(name='n', mesh=mesh, hasOld=1)
    source = Variable()

    v0 = ((0,), (0,))


    a.faceGrad.constrain(v0, where=mesh.exteriorFaces)
    n.faceGrad.constrain(v0, where=mesh.exteriorFaces)

    # Radial velocity - 1 / r
    r = (mesh.x ** 2 + mesh.y ** 2) ** 0.5

    v0 = v

    vx = v0 * mesh.x / r ** 2
    vy = v0 * mesh.y / r ** 2


    x_hat = [1.0, 0.0]
    y_hat = [0.0, 1.0]

    vr = vx * x_hat + vy * y_hat

    a.setValue(UniformNoiseVariable(mesh, minimum=0, maximum=0.001))
    n.setValue(UniformNoiseVariable(mesh, minimum=0, maximum=0.001))

    eq_a = (TransientTerm(var=a) ==
            + DiffusionTerm(coeff=1, var=a)
            - ConvectionTerm(coeff=vr, var=a)
            + source * a0 * ((mesh.x ** 2 + mesh.y ** 2) < 4)
            - DiffusionTerm(coeff=a * alpha / (n + n0) ** 2, var=n))


    eq_n = (TransientTerm(var=n) ==
            DiffusionTerm(coeff=D, var=n)
            - ConvectionTerm(coeff=vr, var=n)
            + ImplicitSourceTerm(coeff=beta, var=a)
            - ImplicitSourceTerm(coeff=1, var=n))

    eq = eq_a & eq_n

    elapsed = 0.0


    ysol = []

    i = 0
    while elapsed < duration:
        print(elapsed, a.value.mean())

        a.updateOld()
        n.updateOld()

        source.value = 1 - np.exp(-elapsed * rate)

        elapsed += dt

        res = 1e5
        old_res = res * 2
        step = 0
        while res > 1 and step < 10 and old_res / res > 1.01:
            old_res = res

            res = eq.sweep(dt=dt)

            a.setValue(1e-11, where=a<0)
            n.setValue(1e-11, where=n<0)

            step += 1


        if i % record_steps == 0:

            ysol.append([a.value.copy(),
                          n.value.copy()])



        i += 1

    np.save(savename+'.npy', ysol)


if __name__ == '__main__':

    a0 = 1
    v = 1
    run_simulation(duration=2001, record_steps=5, v=v, a0=a0, radius=50, n0=5,
                savename='a0_{:.3f}_v_{:.3f}'.format(a0, v))
