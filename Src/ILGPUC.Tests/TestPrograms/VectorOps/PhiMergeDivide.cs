// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: PhiMergeDivide.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: PhiMergeDivide
// out[i] = a[i] > b[i] ? a[i] / b[i] : a[i]
// a = [8, 3, 9], b = [2, 4, 3] -> [4, 3, 3]
// Expected output: 4 3 3

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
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
}

static class Program
{
    static void Main()
    {
        using var context = Context.Create(b => b.Default());
        using var accelerator = context.GetPreferredDevice(preferCPU: true)
            .CreateAccelerator(context);
        var stream = accelerator.DefaultStream;

        float[] aData = [8f, 3f, 9f];
        float[] bData = [2f, 4f, 3f];
        using var a = stream.Allocate1D(aData);
        using var b = stream.Allocate1D(bData);
        using var output = stream.Allocate1D<float>(3);
        stream.Launch(
            (Index1D)3,
            index => Kernels.PhiMergeDivideKernel(
                index, a.View, b.View, output.View));
        stream.Synchronize();

        var data = output.GetAsArray1D();
        foreach (var v in data)
            Console.WriteLine(v);
    }
}
