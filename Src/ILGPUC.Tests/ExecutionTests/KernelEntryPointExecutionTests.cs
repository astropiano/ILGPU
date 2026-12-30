// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: KernelEntryPointExecutionTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------


// disable: max_line_length
using ILGPUC.Backends;
using ILGPUC.Tests.Framework;
using System.Threading.Tasks;
using Xunit;
using Xunit.Abstractions;

namespace ILGPUC.Tests.ExecutionTests;

public abstract class KernelEntryPointExecutionTests : ExecutionTestBase
{
    protected KernelEntryPointExecutionTests(ITestOutputHelper output, BackendType backend)
        : base(output, backend) { }

    [SkippableFact]
    public async Task Index1D_ProducesCorrectOutput()
    {
        // Each thread stores its index: 0, 1, 2, 3
        await VerifyProgramOutputAsync(
            "TestPrograms/KernelEntryPoint/Index1D.cs",
            ["Kernels.Index1DKernel"],
            ["0", "1", "2", "3"]);
    }

    [SkippableFact]
    public async Task Index2D_ProducesCorrectOutput()
    {
        // Index2D(2,2), width=2: data[X+Y*2] = X+Y*1000
        // data[0]=0, data[1]=1, data[2]=1000, data[3]=1001
        await VerifyProgramOutputAsync(
            "TestPrograms/KernelEntryPoint/Index2D.cs",
            ["Kernels.Index2DKernel"],
            ["0", "1", "1000", "1001"]);
    }

    [SkippableFact]
    public async Task Index3D_ProducesCorrectOutput()
    {
        // Index3D(2,2,2), width=2, height=2: data[X+Y*2+Z*4] = X+Y*100+Z*10000
        await VerifyProgramOutputAsync(
            "TestPrograms/KernelEntryPoint/Index3D.cs",
            ["Kernels.Index3DKernel"],
            ["0", "1", "100", "101", "10000", "10001", "10100", "10101"]);
    }

    [SkippableFact]
    public async Task Index1DTailExtent_ProducesCorrectOutput()
    {
        // Extent 1027 = 13 * 79 never fills the last threadgroup: the
        // dispatch must still cover the tail. Program prints the count of
        // positions holding a wrong value, then the last element.
        await VerifyProgramOutputAsync(
            "TestPrograms/KernelEntryPoint/Index1DTailExtent.cs",
            ["Kernels.Index1DTailExtentKernel"],
            ["0", "1027"]);
    }

    [SkippableFact]
    public async Task Index1DParallelExtent_ProducesCorrectOutput()
    {
        // The CPU launcher runs lane chunks through Parallel.For once the
        // chunk count hits 64. Four launches cover deep parallelism, the
        // exact threshold, the serial fallback just below it, and a
        // parallel tail chunk — each prints its wrong-element count.
        await VerifyProgramOutputAsync(
            "TestPrograms/KernelEntryPoint/Index1DParallelExtent.cs",
            ["Kernels.Index1DParallelKernel"],
            ["0", "0", "0", "0"]);
    }
}
