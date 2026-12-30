// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: WarpRowNorm.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: WarpRowNorm
// One warp per row: sum of squares (positive elements add, negative
// subtract -> multi-block loop body), warp all-reduce, then multiply the
// row by 1/sqrt(mean + eps).
//   row0 = [ 2, 6, 2, 6, 2, 6, 2, 6]: sum=160, mean=20, eps=5 -> invStd=0.2
//   row1 = [ 1,-3, 1,-3, 1,-3, 1,-3]: sum=-32, mean=-4, eps=5 -> invStd=1
// Expected output: 0.4 1.2 0.4 1.2 0.4 1.2 0.4 1.2 1 -3 1 -3 1 -3 1 -3

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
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

static class Program
{
    static void Main()
    {
        using var context = Context.Create(b => b.Default());
        using var accelerator = context.GetPreferredDevice(preferCPU: true)
            .CreateAccelerator(context);
        var stream = accelerator.DefaultStream;

        const int rows = 2, columns = 8;
        float[] inputData =
        [
            2f, 6f, 2f, 6f, 2f, 6f, 2f, 6f,
            1f, -3f, 1f, -3f, 1f, -3f, 1f, -3f,
        ];
        using var input = stream.Allocate1D(inputData);
        using var output = stream.Allocate1D<float>(rows * columns);
        stream.Launch(
            (Index1D)(rows * accelerator.WarpSize),
            index => Kernels.WarpRowNormKernel(
                index, columns, 5f, input.View, output.View));
        stream.Synchronize();

        var data = output.GetAsArray1D();
        foreach (var v in data)
            Console.WriteLine(v);
    }
}
