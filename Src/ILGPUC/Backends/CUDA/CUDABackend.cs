// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: CUDABackend.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using ILGPUC.Compilers;
using ILGPUC.IR.Transformations;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;

namespace ILGPUC.Backends.Cuda;

/// <summary>
/// Represents a general ILGPU backend.
/// </summary>
/// <remarks>
/// Constructs a new generic backend.
/// </remarks>
/// <param name="arch">The Cuda architecture.</param>
/// <param name="isa">The Cuda ISA.</param>
sealed class CudaBackend(AcceleratorArchitecture arch, CudaInstructionSet isa) :
    Backend(
        BackendType.Cuda,
        AcceleratorType.Cuda,
        CudaAcceleratorCapabilities.FromArchitecture(arch))
{
    /// <summary>
    /// Standard NVIDIA SM arch tags (major*10 + minor) supported by current
    /// nvcc releases: Turing through Blackwell.
    /// </summary>
    private static readonly int[] s_sassArchTags =
        [75, 80, 86, 87, 89, 90, 100, 101, 103, 120, 121];

    /// <summary>
    /// Returns the current warp size (if available).
    /// </summary>
    public override int? CurrentWarpSize => 32;

    /// <summary>
    /// Returns the underlying language configuration.
    /// </summary>
    public override LanguageConfiguration LanguageConfiguration { get; } =
        new CudaLanguageConfiguration();

    /// <inheritdoc/>
    public override LauncherEmitter CreateLauncherEmitter() =>
        new CudaLauncherEmitter();

    /// <inheritdoc/>
    public override CompiledKernelEmitter CreateCompiledKernelEmitter() =>
        new CudaCompiledKernelEmitter(arch, isa);

    /// <inheritdoc/>
    protected override ArchitectureSpecification GetArchitectureSpecification() =>
        new(Capabilities, CurrentWarpSize, arch, SupportsViews: false);

    /// <inheritdoc/>
    public override async Task<CompilationResult?> CompileSourceAsync<TManager>(
        CodeGenerationResult source,
        TManager manager,
        CancellationToken ct = default)
    {
        // Target the selected architecture explicitly — nvcc without
        // -gencode would emit its own default arch, which can mismatch the
        // codegen target. Emit SASS for every standard arch at or above the
        // codegen arch (SASS is not forward-compatible and old drivers
        // reject fatbins carrying PTX they cannot JIT, so no compute_XX
        // entries): one artifact then loads on any GPU >= the codegen arch.
        var minArchTag = arch.Major * 10 + arch.Minor;
        var gencodes = string.Join(" ", s_sassArchTags
            .Where(tag => tag >= minArchTag)
            .Select(tag => $"-gencode arch=compute_{tag},code=sm_{tag}"));
        return await manager.CompileAsync(new CompileRequest
        {
            SourceCode = source.SourceCode,
            Target = CompilationTarget.Cuda,
            OutputType = OutputType.Binary,
            CudaFlags = gencodes,
        }, ct).ConfigureAwait(false);
    }
}
