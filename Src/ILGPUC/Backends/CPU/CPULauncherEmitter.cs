// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: CPULauncherEmitter.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPUC.IR.ModuleValues;
using System.Collections.Generic;

#pragma warning disable CA1508 // Avoid dead conditional code

namespace ILGPUC.Backends.CPU;

/// <summary>
/// CPU-specific launcher emitter for vectorized CPU execution.
/// Iterates grid/group dimensions and calls KernelEntryPoint directly.
/// Marshals user-facing types (ArrayView, structs with views) to
/// IR types (CPURuntimeView, IR structs) before calling the entry point.
/// </summary>
sealed class CPULauncherEmitter : LauncherEmitter
{
    public override string[] RequiredUsings => [];

    public override bool NeedsKernelArgsStruct => false;

    public override void EmitLaunchBody(
        LauncherEmissionContext ctx,
        List<ParameterInfo> parameters)
    {
        var className = ctx.KernelClassName;
        var pool = ctx.BufferPool;

        // Grid/group iteration
        ctx.WriteLine("long gridSize = config.GridSize;");
        ctx.WriteLine("int groupSize = config.GroupSize;");
        ctx.WriteLine($"int simdWidth = {className}.SIMDWidth;");
        ctx.WriteLine("");

        // Marshal parameters from user-facing types to IR types.
        // For auto-sized launches (IndexDimensions >= 1), the entry point's
        // first parameter is the thread index — pass baseIndex.
        // For grouped launches (IndexDimensions == 0), there is no index
        // parameter — the kernel reads Grid.GlobalThreadIndex internally.
        // For grouped KernelIndex launches, construct a KernelIndex struct
        // below and pass that instead of a bare int.
        var callArgs = new List<string>();
        if (ctx.KernelIndexTypeName is not null)
            callArgs.Add("_m_kernelIndex");
        else if (ctx.IndexDimensions >= 1)
            callArgs.Add("baseIndex");
        foreach (var param in parameters)
        {
            var marshaledName = EmitParameterMarshal(ctx, param, className);
            callArgs.Add(marshaledName);
        }

        if (callArgs.Count > 1) // has marshaled params
            ctx.WriteLine("");

        // Cooperative kernels run one real thread per group member so
        // that shared memory, barriers, and warp primitives have true
        // cross-thread semantics. Each group gets a fresh GroupContext
        // carrying its barrier set and shared-memory allocations.
        if (ctx.CooperativeLaunch && ctx.KernelIndexTypeName is not null)
        {
            EmitCooperativeLaunch(
                ctx, className, callArgs, pool is not null);
            return;
        }

        // CPU uses a flat loop over user-specified work items, processing
        // simdWidth lanes per iteration with bounds masking for the last batch.
        // userExtent is the original number of data elements requested by the
        // user, which may be less than gridSize * groupSize.
        //
        // Grouped kernels that take a KernelIndex step one thread at a time:
        // the vectorized kernel body treats KernelIndex fields as scalars
        // broadcast to every lane, so stepping by simdWidth would skip
        // simdWidth-1 of every simdWidth threads. We pay the full SIMD
        // redundancy for correctness here; proper per-lane KernelIndex
        // vectorization is a larger backend change.
        var stepExpr = ctx.KernelIndexTypeName is not null
            ? "1"
            : "simdWidth";
        var activeLanesExpr = ctx.KernelIndexTypeName is not null
            ? "1"
            : "(int)Math.Min(simdWidth, userExtent - _i)";

        // Append pool or activeLanes to call arguments — both paths bind
        // the pool to the _plocal name.
        if (pool != null)
            callArgs.Add("_plocal");
        else
            callArgs.Add("activeLanes");

        // For multi-dim indices, pass dimension sizes so KernelEntryPoint
        // can decompose linear laneIdx into X/Y/Z components.
        if (ctx.IndexDimensions >= 2)
        {
            callArgs.Add("_dimX");
            callArgs.Add("_dimY");
        }
        if (ctx.IndexDimensions >= 3)
        {
            callArgs.Add("_dimZ");
        }
        var call =
            $"{className}.KernelEntryPoint({string.Join(", ", callArgs)});";

        // Chunks are independent by construction (each lane maps to a
        // disjoint work item; non-cooperative kernels have no cross-lane
        // state), so large launches run chunks in parallel. Each worker
        // thread gets its own BufferPool via Parallel.For thread-locals.
        // Below the threshold Parallel.For's ~10-20us setup is not
        // amortized — keep the serial loop for small launches.
        var poolCtor = pool is not null
            ? $"new {className}.BufferPool(simdWidth)"
            : "(object?)null";
        // Chunk count must be ceil(userExtent/step) — a floored count
        // silently drops the partial tail chunk.
        ctx.WriteLine(
            $"long _chunks = (userExtent + {stepExpr} - 1) / {stepExpr};");
        ctx.WriteLine("if (_chunks >= 64)");
        ctx.OpenScope();
        ctx.WriteLine(
            "System.Threading.Tasks.Parallel.For(0L, _chunks,");
        ctx.WriteLine($"    () => {poolCtor},");
        ctx.WriteLine("    (_c, _s, _tpool) =>");
        ctx.OpenScope();
        ctx.WriteLine($"long _i = _c * {stepExpr};");
        ctx.WriteLine("int baseIndex = (int)_i;");
        ctx.WriteLine($"int activeLanes = {activeLanesExpr};");
        if (pool != null)
        {
            ctx.WriteLine(
                $"var _plocal = ({className}.BufferPool)_tpool!;");
            ctx.WriteLine("_plocal.Clear(baseIndex, activeLanes);");
        }
        if (ctx.KernelIndexTypeName is not null)
            EmitKernelIndexInit(ctx);
        ctx.WriteLine(call);
        ctx.WriteLine("return _tpool;");
        ctx.CloseScope();
        ctx.WriteLine("    , _ => { });");
        ctx.CloseScope(); // parallel branch
        ctx.WriteLine("else");
        ctx.OpenScope();

        // Serial fallback: one pooled buffer object, flat loop.
        if (pool != null)
            ctx.WriteLine(
                $"var _plocal = new {className}.BufferPool(simdWidth);");
        ctx.WriteLine(
            $"for (long _i = 0; _i < userExtent; _i += {stepExpr})");
        ctx.OpenScope();
        ctx.WriteLine("int baseIndex = (int)_i;");
        ctx.WriteLine(
            $"int activeLanes = {activeLanesExpr};");

        // Clear pooled buffers, re-init lane indices, and set active mask
        if (pool != null)
        {
            ctx.WriteLine("_plocal.Clear(baseIndex, activeLanes);");
            ctx.WriteLine("");
        }

        // Construct a KernelIndex struct from (baseIndex, groupSize) for
        // grouped launches whose entry point takes a KernelIndex. Fields
        // are laid out as { long Field0 = GridIndex, int Field1 = GroupIndex }
        // — matching the frontend's flat struct layout for
        // ILGPU.KernelIndex.
        if (ctx.KernelIndexTypeName is not null)
            EmitKernelIndexInit(ctx);

        ctx.WriteLine(call);

        ctx.CloseScope(); // flat loop
        ctx.CloseScope(); // else branch
    }

    /// <summary>
    /// Emits the KernelIndex struct initialization for grouped launches:
    /// { long Field0 = GridIndex, int Field1 = GroupIndex }, matching the
    /// frontend's flat struct layout for <c>ILGPU.KernelIndex</c>.
    /// </summary>
    private static void EmitKernelIndexInit(LauncherEmissionContext ctx)
    {
        var kidxType = ctx.KernelIndexTypeName!;
        ctx.WriteLine($"var _m_kernelIndex = default({kidxType});");
        ctx.WriteLine(
            "_m_kernelIndex.Field0 = (long)(baseIndex / groupSize);");
        ctx.WriteLine(
            "_m_kernelIndex.Field1 = baseIndex % groupSize;");
    }

    /// <summary>
    /// Emits the cooperative grouped launch: for each grid index, a fresh
    /// <c>GroupContext</c> is created and <c>groupSize</c> dedicated
    /// threads execute the entry point with real barrier, shared-memory,
    /// and warp-primitive semantics.
    /// </summary>
    private static void EmitCooperativeLaunch(
        LauncherEmissionContext ctx,
        string? className,
        List<string> callArgs,
        bool pooled)
    {
        var kidxType = ctx.KernelIndexTypeName!;

        // Order matters for the helper's own temps — keep the entry
        // point invocation arguments contiguous.
        callArgs.Add("_ctx");
        callArgs.Add(pooled ? "pool" : "1");

        // Groups are fully independent (own GroupContext, shared memory,
        // barrier set), but each group already spawns groupSize real
        // threads. Parallelizing groups oversubscribes badly (e.g.
        // 8 cores × 256-thread groups), so groups run serially —
        // thread spawn/join per group is the cost, not the group loop.
        ctx.WriteLine(
            "for (long _g = 0; _g < gridSize; _g++)");
        ctx.OpenScope();
        ctx.WriteLine(
            $"using var _ctx = new {className}.GroupContext(" +
            "groupSize, simdWidth);");
        ctx.WriteLine(
            "var _threads = new System.Threading.Thread[groupSize];");
        ctx.WriteLine("for (int _t = 0; _t < groupSize; _t++)");
        ctx.OpenScope();
        ctx.WriteLine("int _tid = _t;");
        ctx.WriteLine("long _grid = _g;");
        ctx.WriteLine(
            "_threads[_t] = new System.Threading.Thread(() =>");
        ctx.OpenScope();
        if (pooled)
        {
            ctx.WriteLine(
                $"var pool = new {className}.BufferPool(simdWidth);");
            ctx.WriteLine("pool.Clear(_tid, 1);");
        }
        ctx.WriteLine($"var _m_kernelIndex = default({kidxType});");
        ctx.WriteLine("_m_kernelIndex.Field0 = _grid;");
        ctx.WriteLine("_m_kernelIndex.Field1 = _tid;");
        ctx.WriteLine(
            $"{className}.KernelEntryPoint({string.Join(", ", callArgs)});");
        ctx.CloseScope();
        ctx.WriteLine(");");
        ctx.WriteLine("_threads[_t].Start();");
        ctx.CloseScope(); // thread spawn loop
        ctx.WriteLine(
            "foreach (var _th in _threads) _th.Join();");
        ctx.CloseScope(); // group loop
    }

    /// <summary>
    /// Emits marshaling code for a single parameter and returns the
    /// variable name to pass to KernelEntryPoint.
    /// </summary>
    private static string EmitParameterMarshal(
        LauncherEmissionContext ctx,
        ParameterInfo param,
        string? className)
    {
        // No marshaling needed if entry point uses the same type
        if (param.EntryPointTypeName is null)
            return param.Name;

        switch (param.Kind)
        {
            case ParameterKind.View:
                // ArrayView<TUser> → CPURuntimeView<TIR>
                var elemType = ctx.GetElementTypeName((ViewType)param.Type);
                var viewVar = $"_m_{param.Name}";
                if (((ViewType)param.Type).ElementType is StructureType)
                {
                    // Struct-element views: the launcher's module and the entry
                    // point's module may use different struct IDs for the same
                    // logical type. Extract the entry point's element type from
                    // its parameter type name (e.g. "CPURuntimeView<struct_1717>"
                    // → "struct_1717"). Create a byte view first (to avoid
                    // depending on the pre-optimization struct ID), then BitCast
                    // to the entry point's element type.
                    var entryViewType = param.EntryPointTypeName
                        ?? $"CPURuntimeView<{elemType}>";
                    // Extract element type: "CPURuntimeView<X>" → "X"
                    const string prefix = "CPURuntimeView<";
                    var entryElemType = entryViewType.StartsWith(
                        prefix,
                        System.StringComparison.Ordinal)
                        ? entryViewType[prefix.Length..^1]
                        : elemType;
                    ctx.WriteLine(
                        $"var {viewVar} = {param.Name}.BaseView.IsValid" +
                        $" ? Unsafe.BitCast<CPURuntimeView<byte>," +
                        $" CPURuntimeView<{entryElemType}>>" +
                        $"(new CPURuntimeView<byte>((byte*)" +
                        $"Unsafe.AsPointer(ref {param.Name}" +
                        $".BaseView.LoadEffectiveAddress()), {param.Name}.Length))" +
                        $" : default(CPURuntimeView<{entryElemType}>);");
                }
                else
                {
                    ctx.WriteLine(
                        $"var {viewVar} = CPURuntimeView<{elemType}>.FromView(" +
                        $"{param.Name}.BaseView);");
                }
                return viewVar;

            case ParameterKind.StructWithViews:
                return EmitStructMarshal(ctx, param, className);

            case ParameterKind.StructPlain:
                return EmitStructMarshal(ctx, param, className);

            default:
                // Primitives — cast to the entry point type to handle
                // signedness mismatches (e.g., user code has sbyte but
                // IR maps Int8 to byte). The cast is harmless for
                // same-type parameters.

                if (param.EntryPointTypeName is not null)
                {
                    // When the IR decomposes a single-field struct to a
                    // scalar (e.g. LambdaClosure { long Offset } → long),
                    // the user launch type is the struct name but the entry
                    // point type is a primitive. A direct C# cast fails —
                    // use Unsafe.BitCast to reinterpret the memory.
                    if (param.LaunchTypeName != null
                        && param.LaunchTypeName != param.EntryPointTypeName
                        && !IsPrimitiveCSharpType(param.LaunchTypeName))
                    {
                        return $"Unsafe.BitCast<{param.LaunchTypeName}, " +
                               $"{param.EntryPointTypeName}>({param.Name})";
                    }
                    return $"({param.EntryPointTypeName}){param.Name}";
                }

                return param.Name;
        }
    }

    /// <summary>
    /// Emits field-by-field marshaling for a struct parameter containing
    /// view fields. Uses <see cref="ParameterInfo.UserFieldAccessors"/>
    /// to access user struct properties, and converts view fields to
    /// <c>CPURuntimeView&lt;T&gt;</c>.
    /// </summary>
    private static string EmitStructMarshal(
        LauncherEmissionContext ctx,
        ParameterInfo param,
        string? className)
    {
        var structType = (StructureType)param.Type;
        var entryTypeName = param.EntryPointTypeName!;
        var accessors = param.UserFieldAccessors;
        var marshaledVar = $"_m_{param.Name}";

        // The struct type is emitted at the same scope level as the
        // Launch method (inside the CompiledKernel class), so no
        // additional qualification is needed.
        var qualifiedType = entryTypeName;

        ctx.WriteLine($"var {marshaledVar} = default({qualifiedType});");

        for (int i = 0; i < structType.NumFields; i++)
        {
            var fieldType = structType.Fields[i];
            var irFieldName = StructureType.GetFieldName(i);
            var userAccessor = accessors is not null && i < accessors.Length
                ? $"{param.Name}.{accessors[i]}"
                : $"{param.Name}.{irFieldName}";

            if (fieldType is ViewType vt)
            {
                // ArrayView<TUser> → CPURuntimeView<TIR>
                var elemName = ctx.GetElementTypeName(vt);
                if (vt.ElementType is StructureType)
                {
                    // Struct-element views: user and IR struct types differ
                    // in name but have identical memory layout. Write the
                    // raw {pointer, length} pair into the struct field
                    // using Unsafe byte manipulation.
                    var tmpView = $"_tmpv_{irFieldName}";
                    ctx.WriteLine(
                        $"if ({userAccessor}.IsValid)");
                    ctx.OpenScope();
                    ctx.WriteLine(
                        $"var {tmpView} = new CPURuntimeView<byte>(" +
                        $"(byte*)Unsafe.AsPointer(ref {userAccessor}" +
                        $".LoadEffectiveAddress()), {userAccessor}.Length);");
                    // Copy 16 bytes (sizeof CPURuntimeView) from tmpView
                    // to the field location in the marshaled struct.
                    // Field0 at offset 0 for Sequential layout.
                    ctx.WriteLine(
                        $"Unsafe.CopyBlockUnaligned(" +
                        $"ref Unsafe.As<{qualifiedType}, byte>(ref {marshaledVar})," +
                        $" ref Unsafe.As<CPURuntimeView<byte>, byte>(ref {tmpView})," +
                        $" (uint)Unsafe.SizeOf<CPURuntimeView<byte>>());");
                    ctx.CloseScope();
                }
                else
                {
                    ctx.WriteLine(
                        $"{marshaledVar}.{irFieldName} = " +
                        $"CPURuntimeView<{elemName}>.FromView(" +
                        $"{userAccessor});");
                }
            }
            else if (fieldType is StructureType nested &&
                nested.HasFlags(TypeFlags.ViewDependent))
            {
                // Nested struct with views — recursive (future extension)
                ctx.WriteLine(
                    $"{marshaledVar}.{irFieldName} = {userAccessor};");
            }
            else if (fieldType is PaddingType padType)
            {
                // Padding fields come from decomposed zero-size structs
                // (e.g., Stride1D.Dense → byte). Use default.
                var primName = GetPrimitiveTypeName(padType, ctx);
                ctx.WriteLine(
                    $"{marshaledVar}.{irFieldName} = default({primName});");
            }
            else
            {
                // Primitive fields — direct assignment via implicit
                // conversions (e.g., LongIndex1D → long).
                // For view-containing structs, skip small fields that
                // come from zero-size stride types (Stride1D.Dense → byte)
                // since the user accessor type doesn't match the IR type.
                if (param.Kind == ParameterKind.StructWithViews
                    && fieldType is PrimitiveType pt && pt.Size <= 2)
                    continue;
                ctx.WriteLine(
                    $"{marshaledVar}.{irFieldName} = {userAccessor};");
            }
        }

        return marshaledVar;
    }

    /// <summary>
    /// Returns the C# type name for a primitive IR type.
    /// </summary>
    private static string GetPrimitiveTypeName(
        TypeValue type,
        LauncherEmissionContext ctx)
    {
        return ctx.GetPrimitiveTypeName(type);
    }

    /// <summary>
    /// Returns true if the given type name is a C# primitive / built-in
    /// numeric type that supports direct casts between each other.
    /// </summary>
    private static bool IsPrimitiveCSharpType(string typeName) =>
        typeName is "bool" or "byte" or "sbyte"
            or "short" or "ushort" or "int" or "uint"
            or "long" or "ulong" or "float" or "double"
            or "Half" or "nint" or "nuint" or "char" or "decimal";
}

#pragma warning restore CA1508 // Avoid dead conditional code
