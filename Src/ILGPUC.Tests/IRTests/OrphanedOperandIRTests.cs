// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: OrphanedOperandIRTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------


// disable: max_line_length
using ILGPUC.Backends;
using ILGPUC.IR;
using ILGPUC.IR.BasicBlockValues;
using ILGPUC.IR.ModuleValues;
using ILGPUC.IR.PureValues;
using ILGPUC.Tests.Framework;
using System.Collections.Generic;
using Xunit;
using Xunit.Abstractions;

namespace ILGPUC.Tests.IRTests;

/// <summary>
/// Structural IR sanity checks on the optimized module. Covers the bug class
/// where a transform leaves an operand referencing a value that is not a
/// member of any block chain — e.g. a phi placeholder created by
/// PhiRewriter.ProcessBlock that was later superseded by a converter-created
/// phi (InferAddressSpaces.RewritePhiValue), while operands rewritten in
/// between still captured the placeholder. Such orphans are invisible to
/// seal-time verification but surface in emitted code as referenced-but-
/// undeclared temporaries.
/// </summary>
public sealed class OrphanedOperandIRTests : BackendTestBase
{
    private readonly CompilationHelper _irHelper =
        new(BackendType.Metal);

    public OrphanedOperandIRTests(ITestOutputHelper output)
        : base(output, BackendType.Metal) { }

    /// <summary>Every BasicBlockValue referenced as an operand (directly or
    /// through a pure-value tree) in the optimized module must be a member of
    /// some block's phi/value chain within the same method — otherwise code
    /// emission references a value it never generates.</summary>
    [SkippableTheory]
    [MemberData(nameof(KernelRegistry.AllKernelNames), MemberType = typeof(KernelRegistry))]
    public void NoOrphanedPhiOperands(string kernelName)
    {
        var unsupported = BackendCapabilities.GetUnsupported(
            Backend,
            KernelRegistry.GetRequiredCapabilities(kernelName));
        Skip.If(
            unsupported != BackendCapability.None,
            $"{Backend} does not support: {unsupported}");

        var module = _irHelper.GetOptimizedModule(
            KernelRegistry.Resolve(kernelName), backendType: Backend);
        var orphans = FindOrphanedPhiOperands(module);
        if (orphans.Count > 0)
        {
            var src = _irHelper.GenerateBackendCode(
                KernelRegistry.Resolve(kernelName), Backend);
            System.IO.File.WriteAllText(
                $"/tmp/orphan-src-{kernelName.Replace('.', '_')}.metal",
                src.SourceCode);
        }
        Assert.True(
            orphans.Count == 0,
            $"{kernelName}: operands reference orphaned phis: " +
            string.Join("; ", orphans));
    }

    /// <summary>
    /// Collects all PhiValues reachable from block value chains, then reports
    /// every phi operand referenced by a chain member that is not itself in a
    /// chain. Scoped to phis because other orphan shapes have known
    /// pre-existing debt (see IRVerifier.VerifyNoOrphanedOperands).
    /// </summary>
    private static List<string> FindOrphanedPhiOperands(Module module)
    {
        var errors = new List<string>();
        foreach (var method in module.Methods)
        {
            if (!method.HasImplementation)
                continue;

            var reachable = new HashSet<ValueId>();
            foreach (var block in method.Blocks)
            {
                foreach (BasicBlockValue value in block)
                    reachable.Add(value.Id);
            }

            var visited = new HashSet<ValueId>();
            foreach (var block in method.Blocks)
            {
                foreach (BasicBlockValue value in block)
                    CollectOrphans(
                        value, method, reachable, visited, errors);
            }
        }
        return errors;
    }

    private static void CollectOrphans(
        Value value,
        Method method,
        HashSet<ValueId> reachable,
        HashSet<ValueId> visited,
        List<string> errors)
    {
        foreach (var operand in value.Values)
        {
            if (operand is PhiValue phiOperand &&
                phiOperand.BasicBlock.Method == method &&
                !reachable.Contains(phiOperand.Id))
            {
                var owner = value is BasicBlockValue bbv
                    ? bbv.BasicBlock.ToReferenceString()
                    : "pure";
                var chainParts = new List<string>();
                for (var p = phiOperand.BasicBlock.FirstPhiValue;
                     p is not null;
                     p = p.Next as PhiValue)
                    chainParts.Add(p.ToReferenceString());
                var chain = string.Join(",", chainParts);
                errors.Add(
                    $"{value.ToReferenceString()} in {owner} references " +
                    $"orphaned {phiOperand.ToReferenceString()} " +
                    $"(claims {phiOperand.BasicBlock.ToReferenceString()}, " +
                    $"args={phiOperand.NumArguments}, " +
                    $"block-phis=[{chain}])");
            }
            if (operand is PureValue pure && visited.Add(pure.Id))
                CollectOrphans(pure, method, reachable, visited, errors);
        }
    }
}
