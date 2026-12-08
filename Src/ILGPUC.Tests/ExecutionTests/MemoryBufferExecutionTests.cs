// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: MemoryBufferExecutionTests.cs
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

public abstract class MemoryBufferExecutionTests : ExecutionTestBase
{
    protected MemoryBufferExecutionTests(ITestOutputHelper output, BackendType backend)
        : base(output, backend) { }

    [SkippableFact]
    public async Task Copy_ProducesCorrectOutput()
    {
        await VerifyProgramOutputAsync(
            "TestPrograms/MemoryBuffer/Copy.cs",
            ["Kernels.CopyKernel"],
            ["100", "200", "300", "400"]);
    }

    [SkippableFact]
    public async Task Scale_ProducesCorrectOutput()
    {
        await VerifyProgramOutputAsync(
            "TestPrograms/MemoryBuffer/Scale.cs",
            ["Kernels.ScaleKernel"],
            ["10", "20", "30", "40"]);
    }

    [SkippableFact]
    public async Task BatchedLaunches_ProduceCorrectOutput()
    {
        // Four launches inside nested MetalStream.BeginBatch scopes; the
        // shared command buffer commits at the outermost dispose and the
        // Synchronize flush makes every launch visible to the readback.
        await VerifyProgramOutputAsync(
            "TestPrograms/MemoryBuffer/BatchedLaunches.cs",
            ["Kernels.ScaleKernel"],
            ["10", "20", "30", "40"]);
    }

    [SkippableFact]
    public async Task WrapHostBuffer_ProducesCorrectOutput()
    {
        // On Metal, Wrap1D wraps caller-owned aligned pages as an MTLBuffer
        // with ownership transferred to the driver deallocator; elsewhere
        // the program uses a managed upload. Both paths read the same
        // values through the kernel.
        await VerifyProgramOutputAsync(
            "TestPrograms/MemoryBuffer/WrapHostBuffer.cs",
            ["Kernels.ScaleKernel"],
            ["20", "40", "60", "80"]);
    }
}
