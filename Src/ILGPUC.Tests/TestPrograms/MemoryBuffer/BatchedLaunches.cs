// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: BatchedLaunches.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: BatchedLaunches
// MetalStream.BeginBatch defers command-buffer commits until the scope
// ends; nested scopes count and only the outermost dispose commits, while
// Synchronize still flushes the pending buffer. Other streams lack
// BeginBatch, so the same launches run unbatched there.
// Expected output: 10 20 30 40

using System;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Metal;

static class Kernels
{
    public static void ScaleKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> input,
        ArrayView1D<int, Stride1D.Dense> output,
        int scale)
    {
        output[index] = input[index] * scale;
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

        int[] inputData = [1, 2, 3, 4];
        using var input = stream.Allocate1D(inputData);
        using var out0 = stream.Allocate1D<int>(1);
        using var out1 = stream.Allocate1D<int>(1);
        using var out2 = stream.Allocate1D<int>(1);
        using var out3 = stream.Allocate1D<int>(1);

        var metalStream = stream as MetalStream;
        using (var outer = metalStream?.BeginBatch())
        {
            stream.Launch(
                (Index1D)1,
                i => Kernels.ScaleKernel(i, input.View, out0.View, 10));
            using (var inner = metalStream?.BeginBatch())
            {
                stream.Launch(
                    (Index1D)1,
                    i => Kernels.ScaleKernel(
                        i, input.View, out1.View, 20));
                stream.Launch(
                    (Index1D)1,
                    i => Kernels.ScaleKernel(
                        i, input.View, out2.View, 30));
            }
            stream.Launch(
                (Index1D)1,
                i => Kernels.ScaleKernel(i, input.View, out3.View, 40));
        }
        stream.Synchronize();

        Console.WriteLine(out0.GetAsArray1D()[0]);
        Console.WriteLine(out1.GetAsArray1D()[0]);
        Console.WriteLine(out2.GetAsArray1D()[0]);
        Console.WriteLine(out3.GetAsArray1D()[0]);
    }
}
