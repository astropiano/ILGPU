// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: NestedEmptyBranch.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------


// disable: max_line_length
// Test program: NestedEmptyBranch
// Short-circuit && produces nested conditionals that share one merge block:
// the outer-false edge and the inner-false edge are both empty branches that
// carry the original value into the merge phi. Each lane's merged value must
// come from the branch it actually took.
// Expected output: 2 1540 2054 2568 3082 3596 4110 16

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void NestedEmptyBranchKernel(
        Index1D index,
        int threshold,
        ArrayView1D<int, Stride1D.Dense> codes,
        ArrayView1D<int, Stride1D.Dense> data)
    {
        var window = codes[index];
        var shift = index.X * 3;
        if (shift + 4 > threshold && index.X + 1 < codes.IntLength)
            window |= codes[index.X + 1] << 8;
        data[index] = window;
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

        var codesData = new int[] { 2, 4, 6, 8, 10, 12, 14, 16 };
        using var codes = stream.Allocate1D(codesData);
        using var data = stream.Allocate1D<int>(codesData.Length);

        stream.Launch(
            (Index1D)codesData.Length,
            index => Kernels.NestedEmptyBranchKernel(
                index, 6, codes.View, data.View));
        stream.Synchronize();

        foreach (var v in data.GetAsArray1D())
            Console.WriteLine(v);
    }
}
