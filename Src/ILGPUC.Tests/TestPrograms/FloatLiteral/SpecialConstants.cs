// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: SpecialConstants.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------


// disable: max_line_length
// Test program: SpecialConstants
// Kernel emits float.NaN and float infinities as literals.
// Expected output: True True True (repeated 4x)

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void SpecialConstantsKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> nanOut,
        ArrayView1D<float, Stride1D.Dense> posInfOut,
        ArrayView1D<float, Stride1D.Dense> negInfOut)
    {
        nanOut[index] = float.NaN;
        posInfOut[index] = float.PositiveInfinity;
        negInfOut[index] = float.NegativeInfinity;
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

        using var nanBuf = stream.Allocate1D<float>(4);
        using var posInfBuf = stream.Allocate1D<float>(4);
        using var negInfBuf = stream.Allocate1D<float>(4);

        stream.Launch(
            (Index1D)4,
            index => Kernels.SpecialConstantsKernel(
                index, nanBuf.View, posInfBuf.View, negInfBuf.View));
        stream.Synchronize();

        var nanData = nanBuf.GetAsArray1D();
        var posInfData = posInfBuf.GetAsArray1D();
        var negInfData = negInfBuf.GetAsArray1D();
        for (int i = 0; i < 4; i++)
            Console.WriteLine(
                $"{float.IsNaN(nanData[i])} " +
                $"{float.IsPositiveInfinity(posInfData[i])} " +
                $"{float.IsNegativeInfinity(negInfData[i])}");
    }
}
