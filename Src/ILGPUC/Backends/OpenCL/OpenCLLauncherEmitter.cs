// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: OpenCLLauncherEmitter.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System.Collections.Generic;

namespace ILGPUC.Backends.OpenCL;

/// <summary>
/// OpenCL-specific launcher emitter using per-argument SetKernelArgumentUnsafe calls.
/// </summary>
sealed class OpenCLLauncherEmitter : PerArgumentLauncherEmitter
{
    private readonly List<int> _subBufferArgs = [];

    public override string[] RequiredUsings => ["using ILGPU.Runtime.OpenCL;"];

    public override bool RequiresBoundsCheckParameter => true;

    protected override void EmitPreamble(LauncherEmissionContext ctx)
    {
        _subBufferArgs.Clear();
        ctx.WriteLine("var clKernel = (CLKernel)GetRuntimeKernel(" +
            "stream.Accelerator!);");
        ctx.WriteLine("var clStream = (CLStream)stream;");
        ctx.WriteLine(
            "var launchConfig = stream.PrepareKernelLaunch(" +
            "clKernel, config);");
        ctx.WriteLine(
            "launchConfig = clKernel" +
            ".GetCombinedSharedMemoryConfig(launchConfig);");
        ctx.WriteLine("");
    }

    protected override void EmitPrimitiveArg(
        LauncherEmissionContext ctx,
        string expression,
        string marshaledTypeName,
        int argIndex)
    {
        ctx.WriteLine(
            $"CLAPI.CurrentAPI.SetKernelArgument(" +
            $"clKernel.KernelPtr, {argIndex}, {expression});");
    }

    protected override int EmitViewArg(
        LauncherEmissionContext ctx,
        string viewImplVar,
        string viewSourceExpr,
        int argIndex)
    {
        // An OpenCL kernel buffer argument must be a cl_mem handle — a view's
        // effective address is only a handle when the view sits at offset 0.
        // Offset views get a temporary clCreateSubBuffer covering their byte
        // region; the buffer is retained by the enqueued command and our
        // reference is released right after the launch call.
        var viewExpr = $"((IArrayView)({viewSourceExpr}))";
        ctx.WriteLine(
            $"var memPtr_{argIndex} = (IntPtr){viewImplVar}.Ptr;");
        ctx.WriteLine(
            $"IntPtr subBuf_{argIndex} = default;");
        ctx.WriteLine(
            $"if (memPtr_{argIndex} != default && " +
            $"memPtr_{argIndex} != {viewExpr}.Buffer.NativePtr) {{");
        ctx.WriteLine(
            $"    CLException.ThrowIfFailed(" +
            $"CLAPI.CurrentAPI.CreateSubBuffer(" +
            $"{viewExpr}.Buffer.NativePtr, " +
            $"new IntPtr((long)memPtr_{argIndex} - " +
            $"(long){viewExpr}.Buffer.NativePtr), " +
            $"new IntPtr({viewExpr}.LengthInBytes), " +
            $"out subBuf_{argIndex}));");
        ctx.WriteLine(
            $"    memPtr_{argIndex} = subBuf_{argIndex}; }}");
        _subBufferArgs.Add(argIndex);
        ctx.WriteLine(
            $"CLAPI.CurrentAPI.SetKernelArgument(" +
            $"clKernel.KernelPtr, {argIndex}, memPtr_{argIndex});");
        argIndex++;
        ctx.WriteLine(
            $"CLAPI.CurrentAPI.SetKernelArgument(" +
            $"clKernel.KernelPtr, {argIndex}, {viewImplVar}.Length);");
        argIndex++;
        return argIndex;
    }

    protected override void EmitPointerArg(
        LauncherEmissionContext ctx,
        string expression,
        int argIndex)
    {
        ctx.WriteLine(
            $"CLAPI.CurrentAPI.SetKernelArgument(" +
            $"clKernel.KernelPtr, {argIndex}, (IntPtr){expression});");
    }

    protected override void EmitPostamble(
        LauncherEmissionContext ctx,
        int nextArgIndex)
    {
        ctx.WriteLine("");
        ctx.WriteLine(
            "var launchResult = " +
            "CLAPI.CurrentAPI.LaunchKernelWithStreamBinding" +
            "<CLAPI.DefaultLaunchHandler>(" +
            "clStream, clKernel, launchConfig);");
        foreach (var index in _subBufferArgs)
        {
            ctx.WriteLine(
                $"if (subBuf_{index} != default) " +
                $"CLAPI.CurrentAPI.ReleaseBuffer(subBuf_{index});");
        }
        ctx.WriteLine("CLException.ThrowIfFailed(launchResult);");
    }
}
