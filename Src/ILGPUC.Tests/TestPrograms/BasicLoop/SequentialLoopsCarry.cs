// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: SequentialLoopsCarry.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------


// disable: max_line_length
// Test program: SequentialLoopsCarry
// A value produced between two loops stays live across a third loop before its
// final use. The pool slot must survive the third loop's per-lane temporaries.
// Expected output (approx): 7.4587 6.4578

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void SequentialLoopsCarryKernel(
        Index1D row,
        int vocabulary,
        ArrayView1D<float, Stride1D.Dense> logits,
        ArrayView1D<float, Stride1D.Dense> gradient,
        ArrayView1D<float, Stride1D.Dense> rowLoss)
    {
        var offset = row * vocabulary;

        var maximum = logits[offset];
        for (var column = 1; column < vocabulary; column++)
            maximum = MathF.Max(maximum, logits[offset + column]);

        var sum = 0.0f;
        for (var column = 0; column < vocabulary; column++)
        {
            var exponential = MathF.Exp(logits[offset + column] - maximum);
            gradient[offset + column] = exponential;
            sum += exponential;
        }

        for (var column = 0; column < vocabulary; column++)
            gradient[offset + column] = gradient[offset + column] / sum;

        rowLoss[row] = MathF.Log(sum) + maximum - logits[offset];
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

        var logitsData = new float[]
        {
            1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f,
            2.0f, 4.0f, 6.0f, 8.0f, 7.0f, 5.0f, 3.0f, 1.0f,
        };
        using var logits = stream.Allocate1D(logitsData);
        using var gradient = stream.Allocate1D<float>(16);
        using var rowLoss = stream.Allocate1D<float>(2);

        stream.Launch(
            (Index1D)2,
            row => Kernels.SequentialLoopsCarryKernel(
                row, 8, logits.View, gradient.View, rowLoss.View));
        stream.Synchronize();

        foreach (var v in rowLoss.GetAsArray1D())
            Console.WriteLine(v);
    }
}
