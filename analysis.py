# -*- coding: utf-8 -*-
"""
Created on Fri Aug 16 10:38:29 2024

@author: mikes
"""

from fipy import (CellVariable, Grid2D, Variable,
                  TransientTerm, DiffusionTerm, ExponentialConvectionTerm,
                  GaussianNoiseVariable, UniformNoiseVariable,
                  FirstOrderAdvectionTerm,
                  ImplicitSourceTerm, Viewer,
                  Gmsh2D)

import numpy as np

import matplotlib.pyplot as plt
import pickle
from scipy.interpolate import griddata


def get_lumps(X, Y, aux, w, min_value):
    lump_locations = []
    # lumps = np.zeros(aux.shape)
    
    # New method
    for y in range(w, aux.shape[0] - w, 1):
        for x in range(w, aux.shape[1] - w, 1):
            
            # Only detect near edge
            if X[y, x] ** 2 + Y[y, x] ** 2 < 45 ** 2:
                continue
            
            if (aux[y, x] == aux[y-w:y+w+1, x-w:x+w+1].max() and aux[y, x] > min_value):
                # lumps[y, x] = 1
            
                lump_locations.append([X[y, x], Y[y, x]])
        
    
    
    # Find location of locally maximal points - old method
    # for y in range(w, aux.shape[0]-w, 1):
    #     for x in range(aux.shape[1]):
            
    #         # Only detect near edge
    #         if X[y, x] ** 2 + Y[y, x] ** 2 < 45 ** 2:
    #             continue
            
    #         if (aux[y, x] == np.roll(aux, w-x, axis=1)[y-w:y+w+1, 0:2 * w + 1].max()
    #             and aux[y, x] > min_value):
    #             lumps[y, x] = 1
            
    #             lump_locations.append([X[y, x], Y[y, x]])
           
    
    
    # # Optional plotting
    # plt.pcolor(aux)
    # for l in lump_locations:
    #     plt.scatter([l[0] + 50], [l[1] + 50], color='r')
        
    # plt.axis('equal')
    # plt.show()
    
    return lump_locations


def track_points(a, mesh, max_dist=5):
    # Finds points that fall off the edge and records positions
    points = []
    final_points = []
    
    x = y = np.linspace(-50, 50, 101)
    X, Y = np.meshgrid(x, y)
    mesh_x = np.vstack((mesh.x.value, mesh.y.value)).T
    for t in range(a.shape[0]):
        
        aux = griddata(mesh_x, a[t], (X, Y))

        # Find points
        new_points = get_lumps(X, Y, aux, w=2, min_value=5)

        # See if an old point is nearby
        for point in points:
            dist = max_dist + 1
            for new in new_points:
                dist = min(dist, ((point[0] - new[0]) ** 2 + (point[1] - new[1]) ** 2) ** 0.5)
                
            if dist > max_dist:
                final_points.append([t] + point)
                
        points = new_points
                
    return final_points



if __name__ == '__main__':
    
    # File to be analysed
    file = 'data/a0_1.500_v_0.100.npy'
    
    aux = np.load(file)[:, 0]
    
    with open('disc_mesh.pkl', 'rb') as f:
        mesh = pickle.load(f)
        
    points = track_points(aux, mesh)
    points = np.array(points)
    np.savetxt('points.npy', points, delimiter=',')
    
    
    points = np.genfromtxt('points.npy', delimiter=',')
    
    t, points = points[:, 0], points[:, 1:]
    
    points[:, 0] -= 2
    
    theta = np.arctan2(points[:, 1], points[:, 0]) * 180 / np.pi
    
    theta += 180
        
    dtheta = theta[1:] - theta[:-1]            
    dtheta = (dtheta + 180) % (360) - 180
    
    dtheta = np.abs(dtheta)
    
    t *= 5
    
    t = [i + 1 for i in range(len(points))]
    
    fig, axes = plt.subplots(2, 1, sharex=True)
    
    axes[0].scatter(t, theta, color='k')
    axes[0].set_ylim(0, 360)
    axes[0].set_yticks([0, 120, 240, 360])
    axes[0].set_ylabel(r'Angle $\theta$')

    axes[1].axhline(180 * (3 - 5 ** 0.5), label='Golden Angle', color='C1')
    axes[1].scatter(t[1:], dtheta, s=25, color='k')
    axes[1].set_ylim(0, 180)
    axes[1].set_yticks([0, 60, 120, 180])
    axes[1].set_ylabel('Divergence $\phi$')
    
    fig.set_size_inches(5, 4)
    plt.xlim(0, 80)
    plt.xlabel('Peak Number')
    
    # fig.savefig('angle and divergence.pdf', format='pdf', bbox_inches='tight')
    plt.show()
