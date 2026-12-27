// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: Index1DParallelExtent.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: Index1DParallelExtent
// The CPU launcher parallelizes the lane-chunk loop with Parallel.For once
// the chunk count reaches 64; each worker runs its own BufferPool. This
// program launches:
//   1. extent 1Mi — deeply parallel (>>64 chunks at any compiled width),
//      verifies every element (catches pool cross-talk between workers)
//   2. extent 64*width (exactly the threshold) — parallel boundary
//   3. extent 64*width-1 — just under, serial fallback
//   4. extent 1Mi+3 — parallel with a masked tail chunk
// Expected output: four lines, all "0" (bad-element counts).

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void Index1DParallelKernel(
        Index1D index, ArrayView1D<int, Stride1D.Dense> data)
    {
        data[index] = index.X * 3 + 7;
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
        var width = accelerator.WarpSize;

        int Check(int extent)
        {
            using var buffer = stream.Allocate1D<int>(extent);
            stream.Launch(
                (Index1D)extent,
                index => Kernels.Index1DParallelKernel(index, buffer.View));
            stream.Synchronize();
            var data = buffer.GetAsArray1D();
            var bad = 0;
            for (var i = 0; i < data.Length; i++)
                if (data[i] != i * 3 + 7)
                    bad++;
            return bad;
        }

        Console.WriteLine(Check(1 << 20));        // parallel
        Console.WriteLine(Check(64 * width));      // threshold boundary
        Console.WriteLine(Check(64 * width - 1));  // serial fallback
        Console.WriteLine(Check((1 << 20) + 3));   // parallel + tail
    }
}
