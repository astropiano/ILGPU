// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: VectorOpsKernels.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU;
using ILGPU.Runtime;

namespace ILGPUC.Tests.Kernels;

/// <summary>
/// Regression kernels for the vectorized (pooled-SIMD) code generators.
/// Each kernel reproduces a shape that previously emitted invalid source
/// or corrupted pool slots on the CPU backend: scalar-over-vector divides
/// (<c>1.0f / T[]</c>), missing <c>Rcp</c>/<c>Pow</c> dispatch entries,
/// non-scalar values inlined into scalar phi assignments, and pool-slot
/// liveness across multi-block loop bodies.
/// </summary>
static class VectorOpsKernels
{
    /// <summary>
    /// Elementwise Rcp + Pow + an infinity literal. The CPU backend was
    /// missing Rcp/Pow dispatch entries (fell through to the shared scalar
    /// emitter, producing <c>float / float[]</c>) and emitted bare
    /// <c>INFINITY</c> for float.PositiveInfinity.
    /// </summary>
    public static void RcpPowInfinityKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> output)
    {
        float x = a[index];
        float extra = x > 1e30f ? float.PositiveInfinity : 0f;
        output[index] = XMath.Rcp(x) + XMath.Pow(b[index], 2.0f) + extra;
    }

    /// <summary>
    /// A non-scalar value produced inside a conditional and merged via a
    /// phi. The CPU backend inlined the divide into the scalar phi
    /// assignment, producing <c>float / float[]</c>.
    /// </summary>
    public static void PhiMergeDivideKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> output)
    {
        float r;
        if (a[index] > b[index])
            r = a[index] / b[index];
        else
            r = a[index];
        output[index] = r;
    }

    /// <summary>
    /// Warp-cooperative row normalize (rmsnorm shape): a per-lane loop
    /// whose body spans multiple blocks, a warp reduction, a scalar-lhs
    /// divide (<c>1f / sqrt</c>), and a second loop that gathers with an
    /// index derived from a pre-loop value. The CPU pool allocator's
    /// liveness check only detected two-hop self-loops, so the pre-loop
    /// base index slot was reused mid-loop and the gather read garbage.
    /// </summary>
    public static void WarpRowNormKernel(
        Index1D index,
        int columns,
        float epsilon,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output)
    {
        int warp = index.X / Warp.Dimension;
        int lane = index.X % Warp.Dimension;
        int rowBase = warp * columns;

        float sum = 0f;
        for (int c = lane; c < columns; c += Warp.Dimension)
        {
            float v = input[rowBase + c];
            if (v > 0f)
                sum += v * v;
            else
                sum -= v * v;
        }

        float total = Warp.AllReduce(sum, (l, r) => l + r);
        float invStd = 1f / XMath.Sqrt(total / columns + epsilon);

        for (int c = lane; c < columns; c += Warp.Dimension)
            output[rowBase + c] = input[rowBase + c] * invStd;
    }
}
