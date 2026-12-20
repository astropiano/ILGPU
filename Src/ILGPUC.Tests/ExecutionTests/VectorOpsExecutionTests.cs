// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: VectorOpsExecutionTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPUC.Backends;
using ILGPUC.Tests.Framework;
using System.Threading.Tasks;
using Xunit;
using Xunit.Abstractions;

namespace ILGPUC.Tests.ExecutionTests;

/// <summary>
/// Regression tests for vectorized scalar/vector mixing. Each program
/// reproduces a generated-code bug that the CPU backend emitted
/// (invalid C# or corrupt pool-slot reuse); all of them are also valid
/// kernels on the GPU backends.
/// </summary>
public abstract class VectorOpsExecutionTests : ExecutionTestBase
{
    protected VectorOpsExecutionTests(
        ITestOutputHelper output, BackendType backend)
        : base(output, backend) { }

    [SkippableFact]
    public async Task RcpPowInfinity_ProducesCorrectOutput()
    {
        await VerifyProgramOutputWithToleranceAsync(
            "TestPrograms/VectorOps/RcpPowInfinity.cs",
            ["Kernels.RcpPowInfinityKernel"],
            ["9.25", "25.5", "1.125"]);
    }

    [SkippableFact]
    public async Task PhiMergeDivide_ProducesCorrectOutput()
    {
        await VerifyProgramOutputWithToleranceAsync(
            "TestPrograms/VectorOps/PhiMergeDivide.cs",
            ["Kernels.PhiMergeDivideKernel"],
            ["4", "3", "3"]);
    }

    [SkippableFact]
    public async Task WarpRowNorm_ProducesCorrectOutput()
    {
        await VerifyProgramOutputWithToleranceAsync(
            "TestPrograms/VectorOps/WarpRowNorm.cs",
            ["Kernels.WarpRowNormKernel"],
            [
                "0.4", "1.2", "0.4", "1.2", "0.4", "1.2", "0.4", "1.2",
                "1", "-3", "1", "-3", "1", "-3", "1", "-3",
            ]);
    }
}
