// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: RcpPowInfinity.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: RcpPowInfinity
// out[i] = Rcp(a[i]) + Pow(b[i], 2) + (a[i] > 1e30f ? +inf : 0)
// a = [4, 2, 8], b = [3, 5, 1] -> [0.25+9, 0.5+25, 0.125+1]
// Expected output: 9.25 25.5 1.125

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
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
}

static class Program
{
    static void Main()
    {
        using var context = Context.Create(b => b.Default());
        using var accelerator = context.GetPreferredDevice(preferCPU: true)
            .CreateAccelerator(context);
        var stream = accelerator.DefaultStream;

        float[] aData = [4f, 2f, 8f];
        float[] bData = [3f, 5f, 1f];
        using var a = stream.Allocate1D(aData);
        using var b = stream.Allocate1D(bData);
        using var output = stream.Allocate1D<float>(3);
        stream.Launch(
            (Index1D)3,
            index => Kernels.RcpPowInfinityKernel(
                index, a.View, b.View, output.View));
        stream.Synchronize();

        var data = output.GetAsArray1D();
        foreach (var v in data)
            Console.WriteLine(v);
    }
}
