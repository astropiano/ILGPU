// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: AtomicCompareExchange.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------


// disable: max_line_length
// Test program: AtomicCompareExchange
// Thread 0 seeds data[0] = 5, performs a successful CAS (compare 5,
// value 42) which must return the old value 5 and store 42, then a
// failing CAS (compare 5 against stored 42) which must return 42 and
// leave data[0] untouched.
// Expected output:
// 5
// 42
// 42
// 42
//
// Regression test: the frontend passed the C# (compare, value) operands
// positionally into CreateAtomicCAS(target, value, compare), swapping
// expected/desired on every backend; Metal additionally lowered the CAS
// to atomic_compare_exchange_weak_explicit directly, which returns bool
// instead of the old value and requires an lvalue for *expected.
// CAS operands ride in as kernel parameters because the CPU backend's
// vectorized atomic intrinsics take spans — raw literals do not
// broadcast there.

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void AtomicCompareExchangeKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> data,
        int compare1,
        int value1,
        int compare2,
        int value2)
    {
        if (index != 0)
            return;

        data[0] = 5;
        data[1] = Atomic.CompareExchange(ref data[0], compare1, value1);
        data[2] = data[0];
        data[3] = Atomic.CompareExchange(ref data[0], compare2, value2);
        data[4] = data[0];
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

        using var buffer = stream.Allocate1D<int>(5);
        buffer.MemSetToZero();
        stream.Launch(
            (Index1D)1,
            index => Kernels.AtomicCompareExchangeKernel(
                index, buffer.View, 5, 42, 5, 99));
        stream.Synchronize();

        var data = buffer.GetAsArray1D();
        Console.WriteLine(data[1]);
        Console.WriteLine(data[2]);
        Console.WriteLine(data[3]);
        Console.WriteLine(data[4]);
    }
}
