// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: Reciprocal.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------


// disable: max_line_length
// Test program: Reciprocal
// Kernel computes 1.0f / x per element, which lowers to the unary Rcp op.
// Input: [2,4,5,8], Expected output: 0.5 0.25 0.2 0.125

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void ReciprocalKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> result)
    {
        result[index] = 1.0f / input[index];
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

        var inputData = new float[] { 2.0f, 4.0f, 5.0f, 8.0f };
        using var inputBuf = stream.Allocate1D(inputData);
        using var resultBuf = stream.Allocate1D<float>(4);

        stream.Launch(
            (Index1D)4,
            index => Kernels.ReciprocalKernel(index, inputBuf.View, resultBuf.View));
        stream.Synchronize();

        var data = resultBuf.GetAsArray1D();
        foreach (var v in data)
            Console.WriteLine(v);
    }
}
