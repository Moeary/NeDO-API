"""Bending across MD sewing lines where each edge bounds exactly one triangle."""
import numpy as np
import torch
import warp as wp

from nedo.energy.kernels import normal_derivative
from nedo.warp_utils import from_torch, warp_stream


@wp.kernel(enable_backward=False)
def _hinge_gradients(
    candidate: wp.array[wp.vec3],
    indices: wp.array2d[wp.int32],
    target: wp.array[float],
    weights: wp.array[float],
    gain: wp.array[float],
    output: wp.array[wp.vec3],
):
    hinge = wp.tid()
    a, b = candidate[indices[hinge, 0]], candidate[indices[hinge, 1]]
    left = 0.5 * (candidate[indices[hinge, 2]] + candidate[indices[hinge, 3]])
    right = 0.5 * (candidate[indices[hinge, 4]] + candidate[indices[hinge, 5]])
    ra, rb, rc, rd = left-a, right-a, right-b, left-b
    n1_raw, n2_raw, edge = wp.cross(ra,rb), wp.cross(rc,rd), right-left
    l1,l2,le = wp.length(n1_raw),wp.length(n2_raw),wp.length(edge)
    ga,gb,lc,rdc = wp.vec3(0.0),wp.vec3(0.0),wp.vec3(0.0),wp.vec3(0.0)
    if gain[0] != 0.0 and wp.min(wp.min(l1,l2),le) >= 1.0e-6:
        n1,n2,t = n1_raw/l1,n2_raw/l2,edge/le
        cross = wp.cross(n1,n2)
        c,s = wp.dot(n1,n2),wp.dot(cross,t)
        angle = wp.atan2(s,c) - target[hinge]
        wrapped = wp.atan2(wp.sin(angle),wp.cos(angle))
        deviation = wp.sign(wrapped) * wp.max(wp.abs(wrapped)-0.26,0.0)
        scale = gain[0] * weights[hinge] * deviation / (c*c+s*s)
        dc,ds = -s*scale,c*scale
        g1 = normal_derivative(n1,l1,dc*n2+ds*wp.cross(n2,t))
        g2 = normal_derivative(n2,l2,dc*n1+ds*wp.cross(t,n1))
        ge = normal_derivative(t,le,ds*cross)
        xa,xb = wp.cross(rb,g1),wp.cross(g1,ra)
        xc,xd = wp.cross(rd,g2),wp.cross(g2,rc)
        ga,gb = -xa-xb,-xc-xd
        lc,rdc = 0.5*(xa+xd-ge),0.5*(xb+xc+ge)
    p=6*hinge
    output[p] = ga
    output[p+1] = gb
    output[p+2] = lc
    output[p+3] = lc
    output[p+4] = rdc
    output[p+5] = rdc


@wp.kernel(enable_backward=False)
def _sum_unique(
    vertices: wp.array[wp.int32],
    ranges: wp.array[wp.int32],
    slots: wp.array[wp.int32],
    source: wp.array[wp.vec3],
    gain: wp.array[float],
    destination: wp.array[wp.vec3],
):
    row = wp.tid()
    if gain[0] == 0.0:
        return
    total = wp.vec3(0.0)
    for i in range(ranges[row], ranges[row+1]):
        total = total + source[slots[i]]
    index = vertices[row]
    destination[index] = destination[index] + total


class SewingBend:
    def __init__(self, indices, rest_angles, distance_weight, device):
        flat = indices.ravel()
        vertices,count = np.unique(flat,return_counts=True)
        bounds = np.r_[0,np.cumsum(count)].astype(np.int32)
        def copy(x):
            return torch.from_numpy(x).to(device)
        self.hinges = len(indices)
        self.vertices = len(vertices)
        self.gain = torch.zeros(1,dtype=torch.float32,device=device)
        self.rows = torch.empty((flat.size,3),dtype=torch.float32,device=device)
        self.indices = copy(indices)
        self.angles = copy(rest_angles)
        self.weights = copy(distance_weight)
        self.vertex_ids = copy(vertices)
        self.ranges = copy(bounds)
        self.slots = copy(np.argsort(flat,kind="stable").astype(np.int32))
        self.hinge_inputs = [from_torch(x) for x in (self.indices,self.angles,self.weights,self.gain)]
        rows_wp = from_torch(self.rows,dtype=wp.vec3)
        self.hinge_inputs.append(rows_wp)
        self.sum_inputs = [from_torch(x) for x in (self.vertex_ids,self.ranges,self.slots)] + [rows_wp,from_torch(self.gain)]

    def set_gain(self, gain):
        self.gain.fill_(gain)

    def apply(self, candidate, gradient):
        with wp.ScopedStream(warp_stream(candidate.device),sync_enter=False,sync_exit=False):
            wp.launch(_hinge_gradients,self.hinges,inputs=[from_torch(candidate,dtype=wp.vec3),*self.hinge_inputs])
            wp.launch(_sum_unique,self.vertices,inputs=[*self.sum_inputs,from_torch(gradient,dtype=wp.vec3)])
