// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: BinaryFloatOpExecutionTests.cs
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

public abstract class BinaryFloatOpExecutionTests : ExecutionTestBase
{
    protected BinaryFloatOpExecutionTests(ITestOutputHelper output, BackendType backend)
        : base(output, backend) { }

    [SkippableFact]
    public async Task Pow_ProducesCorrectOutput()
    {
        // Input: [1.5,2,3,0.5] → x^2 = [2.25,4,9,0.25]
        await VerifyProgramOutputWithToleranceAsync(
            "TestPrograms/BinaryFloatOp/Pow.cs",
            ["Kernels.PowKernel"],
            ["2.25", "4", "9", "0.25"]);
    }
}
