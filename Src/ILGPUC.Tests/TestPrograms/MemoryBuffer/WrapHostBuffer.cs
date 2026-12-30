// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: WrapHostBuffer.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: WrapHostBuffer
// MetalAccelerator.Wrap1D wraps page-aligned host memory as a shared-mode
// MTLBuffer without copying; takeOwnership hands the pages to a driver
// deallocator block that frees them with NativeMemory.AlignedFree when the
// buffer's last driver reference drops. Other accelerators take the managed
// upload path with identical output.
// Expected output: 20 40 60 80

using System;
using System.Runtime.InteropServices;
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
    static unsafe void Main()
    {
        using var context = Context.Create(b => b.Default());
        using var accelerator = context.GetPreferredDevice(preferCPU: true)
            .CreateAccelerator(context);
        var stream = accelerator.DefaultStream;

        const int n = 4;
        using var output = stream.Allocate1D<int>(n);

        if (accelerator is MetalAccelerator metal)
        {
            var mem = NativeMemory.AlignedAlloc(
                (nuint)(n * sizeof(int)), 16384);
            try
            {
                for (var i = 0; i < n; i++)
                    ((int*)mem)[i] = i + 1;
                using var input = metal.Wrap1D<int>(
                    mem, n, takeOwnership: true);
                mem = null;
                stream.Launch(
                    (Index1D)n,
                    i => Kernels.ScaleKernel(
                        i, input.View, output.View, 20));
            }
            finally
            {
                if (mem != null)
                    NativeMemory.AlignedFree(mem);
            }
        }
        else
        {
            int[] inputData = [1, 2, 3, 4];
            using var input = stream.Allocate1D(inputData);
            stream.Launch(
                (Index1D)n,
                i => Kernels.ScaleKernel(i, input.View, output.View, 20));
        }
        stream.Synchronize();

        foreach (var v in output.GetAsArray1D())
            Console.WriteLine(v);
    }
}
