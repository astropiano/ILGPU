// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: UnaryFloatOpExecutionTests.cs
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

public abstract class UnaryFloatOpExecutionTests : ExecutionTestBase
{
    protected UnaryFloatOpExecutionTests(ITestOutputHelper output, BackendType backend)
        : base(output, backend) { }

    [SkippableFact]
    public async Task Reciprocal_ProducesCorrectOutput()
    {
        // Input: [2,4,5,8] → 1.0f/x = [0.5,0.25,0.2,0.125]
        await VerifyProgramOutputWithToleranceAsync(
            "TestPrograms/UnaryFloatOp/Reciprocal.cs",
            ["Kernels.ReciprocalKernel"],
            ["0.5", "0.25", "0.2", "0.125"]);
    }
}
