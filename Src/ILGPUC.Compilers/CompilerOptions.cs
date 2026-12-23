// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: CompilerOptions.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------


// disable: max_line_length
using System;

namespace ILGPUC.Compilers;

/// <summary>
/// Configurable paths for GPU compilers.
/// </summary>
public sealed class CompilerOptions
{
    /// <summary>
    /// Gets the absolute path to the <c>nvcc</c> CUDA compiler executable.
    /// Resolved from <c>ILGPU_NVCC_PATH</c>, then <c>CUDA_PATH</c>
    /// (<c>bin/nvcc</c> beneath it), then <c>PATH</c>; defaults to
    /// <c>/usr/local/cuda/bin/nvcc</c>.
    /// </summary>
    public string NvccPath { get; init; } = ResolveNvccPath();

    private static string ResolveNvccPath()
    {
        var overridePath = Environment.GetEnvironmentVariable("ILGPU_NVCC_PATH");
        if (!string.IsNullOrEmpty(overridePath))
            return overridePath;

        var cudaPath = Environment.GetEnvironmentVariable("CUDA_PATH");
        if (!string.IsNullOrEmpty(cudaPath))
        {
            var candidate = System.IO.Path.Combine(
                cudaPath, "bin",
                OperatingSystem.IsWindows() ? "nvcc.exe" : "nvcc");
            if (System.IO.File.Exists(candidate))
                return candidate;
        }

        var executableName = OperatingSystem.IsWindows() ? "nvcc.exe" : "nvcc";
        var pathVar = Environment.GetEnvironmentVariable("PATH");
        if (pathVar is not null)
        {
            foreach (var dir in pathVar.Split(System.IO.Path.PathSeparator))
            {
                if (string.IsNullOrWhiteSpace(dir))
                    continue;
                var candidate = System.IO.Path.Combine(dir.Trim(), executableName);
                if (System.IO.File.Exists(candidate))
                    return candidate;
            }
        }
        return "/usr/local/cuda/bin/nvcc";
    }

    /// <summary>
    /// Gets the absolute path to the <c>hipcc</c> HIP compiler executable.
    /// Defaults to <c>/opt/rocm/bin/hipcc</c>.
    /// </summary>
    public string HipccPath { get; init; } = "/opt/rocm/bin/hipcc";

    /// <summary>
    /// Gets the absolute path to the <c>xcrun</c> tool used to invoke the Metal compiler.
    /// Defaults to <c>/usr/bin/xcrun</c>.
    /// </summary>
    public string XcrunPath { get; init; } = "/usr/bin/xcrun";

    /// <summary>
    /// Gets the Apple SDK name passed to <c>xcrun -sdk</c> when compiling Metal shaders.
    /// Defaults to <c>macosx</c>.
    /// </summary>
    public string MetalSdk { get; init; } = "macosx";

    /// <summary>
    /// Gets the absolute path to the <c>ocloc</c> Intel OpenCL offline compiler executable.
    /// Defaults to <c>/usr/bin/ocloc</c>.
    /// </summary>
    public string OclocPath { get; init; } = "/usr/bin/ocloc";

    /// <summary>
    /// Gets the absolute path to the <c>clang</c> compiler used for OpenCL C to SPIR-V
    /// compilation. Defaults to <c>/usr/bin/clang</c>.
    /// </summary>
    public string ClangPath { get; init; } = "/usr/bin/clang";
}
