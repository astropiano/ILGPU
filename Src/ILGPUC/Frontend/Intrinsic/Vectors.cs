// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: Vectors.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPUC.IR;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Runtime.Intrinsics;

namespace ILGPUC.Frontend.Intrinsic;

partial class Intrinsics
{
    /// <summary>
    /// Element types supported by <c>System.Runtime.Intrinsics.Vector*&lt;T&gt;</c>
    /// and <c>System.Numerics.Vector&lt;T&gt;</c> instantiations.
    /// </summary>
    private static readonly HashSet<Type> _vectorSupportedElementTypes =
    [
        typeof(byte), typeof(sbyte),
        typeof(short), typeof(ushort),
        typeof(int), typeof(uint),
        typeof(long), typeof(ulong),
        typeof(nint), typeof(nuint),
        typeof(Half), typeof(float), typeof(double),
    ];

    /// <summary>
    /// Handles platform-level <c>IsSupported</c>/<c>IsHardwareAccelerated</c>
    /// getters on the non-generic <c>System.Runtime.Intrinsics.Vector*</c> and
    /// <c>System.Numerics.Vector</c> facade classes: always
    /// <see langword="false"/> on device code, forcing callers onto their
    /// scalar software paths.
    /// </summary>
    private static Value? Vector_IsSupportedPlatform(
        ref InvocationContext context) =>
        context.Builder.CreatePrimitiveValue(context.Location, false);

    /// <summary>
    /// Handles per-element-type <c>IsSupported</c> getters on the generic
    /// <c>Vector*&lt;T&gt;</c> classes: folds to a constant based on the
    /// declaring type's element type argument (e.g.
    /// <c>Vector128&lt;float&gt;.IsSupported</c> is
    /// <see langword="true"/>), which lets dead
    /// <c>ThrowForUnsupportedIntrinsics*BaseType</c> branches be pruned
    /// before emission.
    /// </summary>
    private static Value? Vector_IsSupportedElementType(
        ref InvocationContext context)
    {
        var elementType = context.Method.DeclaringType
            ?.GetGenericArguments()
            is { Length: > 0 } args
                ? args[0]
                : null;
        var supported = elementType is not null &&
            _vectorSupportedElementTypes.Contains(elementType);
        return context.Builder.CreatePrimitiveValue(context.Location, supported);
    }

    /// <summary>
    /// Handles BCL throw helpers that appear on unsupported-type guard paths
    /// (e.g. <c>ThrowHelper.ThrowNotSupportedException</c> and
    /// <c>Vector*.ThrowForUnsupportedIntrinsics*BaseType</c>). Their bodies
    /// allocate exception objects — class types the frontend rejects — so the
    /// calls would otherwise survive as undefined references. Emits a device
    /// debug assertion instead, which is stripped unless assertions are
    /// enabled.
    /// </summary>
    private static Value? Throw_Unsupported(ref InvocationContext context)
    {
        var builder = context.Builder;
        var location = context.Location;
        builder.CreateDebugAssert(
            location,
            builder.CreatePrimitiveValue(location, false),
            builder.CreatePrimitiveValue(
                location,
                $"unsupported BCL path: {context.Method.DeclaringType?.Name}." +
                    context.Method.Name));
        return builder.UndefinedValue;
    }

    /// <summary>
    /// Handles <c>System.ThrowHelper.GetResourceString</c> /
    /// <c>System.SR.GetResourceString</c> lookups that feed dead throw paths.
    /// Returns a constant string so surrounding dead code still type-checks.
    /// </summary>
    private static Value? Throw_GetResourceString(ref InvocationContext context)
    {
        var builder = context.Builder;
        return builder.CreatePrimitiveValue(context.Location, string.Empty);
    }

    /// <summary>
    /// Registers intrinsic entries for BCL types that cannot be referenced in
    /// the generated registries: <c>System.ThrowHelper</c> and
    /// <c>System.SR</c> are internal types, so the XML/T4 pipeline's
    /// <c>typeof(...)</c> emission cannot name them. Their members back dead
    /// throw paths in <c>Vector*&lt;T&gt;</c> and <c>Unsafe</c> BCL bodies
    /// (<c>ThrowForUnsupportedIntrinsicsVector*BaseType</c>,
    /// <c>ThrowNotSupportedException</c>, <c>GetResourceString</c>).
    /// </summary>
    private static void InitializeInternalTypeIntrinsics()
    {
        var corelib = typeof(Vector128).Assembly;
        var throwHelper = corelib.GetType("System.ThrowHelper");
        var sr = corelib.GetType("System.SR");
        foreach (var source in new[]
            { throwHelper, sr }.Where(t => t is not null)
            .SelectMany(t => t!.GetMethods(GeneratorBindingFlags)))
        {
            IntrinsicGenerator? generator = null;
            if (source.Name.StartsWith("Throw", StringComparison.Ordinal))
                generator = Throw_Unsupported;
            else if (source.Name.Contains("GetResourceString"))
                generator = Throw_GetResourceString;
            if (generator is null)
                continue;
            _generators[(source.Module, source.MetadataToken)] = generator;
        }
    }
}
