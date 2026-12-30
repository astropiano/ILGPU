// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: LoopInvariantCarry.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------


// disable: max_line_length
// Test program: LoopInvariantCarry
// Row-times-inner is a loop-invariant value used by the address computation in
// every iteration of a multi-block loop body. Its buffer-pool slot must stay
// live for the whole loop.
// Expected output: 11 14 17 20 23 30 37 44

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void LoopInvariantCarryKernel(
        Index1D index,
        int inner,
        int columns,
        ArrayView1D<int, Stride1D.Dense> left,
        ArrayView1D<int, Stride1D.Dense> right,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        var row = index.X / columns;
        var column = index.X - row * columns;
        var value = 0;
        for (var k = 0; k < inner; k++)
            value += left[row * inner + k] * right[k * columns + column];
        output[index] = value;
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

        var leftData = new int[] { 1, 2, 3, 4, 5, 6, 7, 8 };
        var rightData = new int[] { 1, 2, 3, 4, 5, 6, 7, 8 };
        using var left = stream.Allocate1D(leftData);
        using var right = stream.Allocate1D(rightData);
        using var output = stream.Allocate1D<int>(8);

        stream.Launch(
            (Index1D)8,
            index => Kernels.LoopInvariantCarryKernel(
                index, 2, 4, left.View, right.View, output.View));
        stream.Synchronize();

        var data = output.GetAsArray1D();
        foreach (var v in data)
            Console.WriteLine(v);
    }
}
