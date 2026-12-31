// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: FloatLiteralExecutionTests.cs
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

public abstract class FloatLiteralExecutionTests : ExecutionTestBase
{
    protected FloatLiteralExecutionTests(ITestOutputHelper output, BackendType backend)
        : base(output, backend) { }

    [SkippableFact]
    public async Task SpecialConstants_ProducesCorrectOutput()
    {
        // Emits float.NaN and both infinities as literals; each output
        // buffer must hold its constant in every element.
        await VerifyProgramOutputAsync(
            "TestPrograms/FloatLiteral/SpecialConstants.cs",
            ["Kernels.SpecialConstantsKernel"],
            ["True True True", "True True True",
             "True True True", "True True True"]);
    }
}
