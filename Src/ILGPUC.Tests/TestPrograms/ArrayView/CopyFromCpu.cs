// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: CopyFromCpu.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------


// disable: max_line_length
// Test program: CopyFromCpu
// Uploads a host array through the CopyFromCPU view extension, copies it
// through a kernel, and prints the result.
// Expected output: 3 5 7 9

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void PassThroughKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> source,
        ArrayView1D<int, Stride1D.Dense> target)
    {
        target[index] = source[index];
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

        int[] input = [3, 5, 7, 9];
        using var source = stream.Allocate1D<int>(input.Length);
        using var target = stream.Allocate1D<int>(input.Length);

        // Exercise the ArrayView1D Dense CopyFromCPU overload explicitly:
        // Allocate1D(input) does not route through this overload.
        source.View.CopyFromCPU(stream, input);
        stream.Synchronize();

        stream.Launch(
            (Index1D)input.Length,
            index => Kernels.PassThroughKernel(index, source.View, target.View));
        stream.Synchronize();

        var data = target.GetAsArray1D();
        foreach (var v in data)
            Console.WriteLine(v);
    }
}
