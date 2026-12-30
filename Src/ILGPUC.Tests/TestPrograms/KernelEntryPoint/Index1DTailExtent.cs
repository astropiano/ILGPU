// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: Index1DTailExtent.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: Index1DTailExtent
// Kernel stores its index + 1 into data over an extent that is never a
// multiple of a power-of-two launch group size, so the dispatch ends in a
// partially filled tail threadgroup.
// Regression: dispatchThreads:threadsPerThreadgroup: silently dropped the
// non-uniform tail group on Metal, leaving the last elements unwritten.
// Expected output: 0 1027

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void Index1DTailExtentKernel(
        Index1D index, ArrayView1D<int, Stride1D.Dense> data)
    {
        data[index] = index.X + 1;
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

        // 1027 = 13 * 79: never a multiple of a power-of-two group size,
        // so the last dispatched threadgroup is always partially filled.
        const int extent = 1027;
        using var buffer = stream.Allocate1D<int>(extent);
        stream.Launch(
            (Index1D)extent,
            index => Kernels.Index1DTailExtentKernel(index, buffer.View));
        stream.Synchronize();

        var data = buffer.GetAsArray1D();
        var bad = 0;
        for (var i = 0; i < data.Length; i++)
            if (data[i] != i + 1)
                bad++;
        Console.WriteLine(bad);
        Console.WriteLine(data[extent - 1]);
    }
}
