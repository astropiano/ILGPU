// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: GeneratedSourceSanityTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------


// disable: max_line_length
using ILGPU;
using ILGPU.Runtime;
using ILGPUC.Backends;
using ILGPUC.Tests.Framework;
using System.Collections.Generic;
using System.Numerics;
using System.Text.RegularExpressions;
using Xunit;
using Xunit.Abstractions;

namespace ILGPUC.Tests.BackendTests;

/// <summary>
/// Source-level sanity checks on generated backend code. These assertions are
/// deliberately cheap (string scanning only, no GPU, no native toolchain) and
/// cover the class of backend bugs where IR operands resolve to values that
/// were never emitted — e.g. superseded phi placeholders left dangling after
/// PhiRewriter.Finish, which produced "use of undeclared identifier 'tmp_N'"
/// failures in Metal output.
/// </summary>
public sealed class GeneratedSourceSanityTests : BackendTestBase
{
    private readonly CompilationHelper _sourceHelper =
        new(BackendType.Metal);

    public GeneratedSourceSanityTests(ITestOutputHelper output)
        : base(output, BackendType.Metal) { }

    /// <summary>Every tmp_N identifier that is referenced in the generated
    /// source must also be declared — either in a declaration statement
    /// (<c>float tmp_1;</c>, <c>int tmp_1, tmp_2;</c>) or defined by an
    /// assignment (<c>tmp_1 = ...;</c>). A read without a definition means a
    /// transform left a dangling operand and the native compiler will reject
    /// the source.</summary>
    [SkippableTheory]
    [MemberData(nameof(KernelRegistry.AllKernelNames), MemberType = typeof(KernelRegistry))]
    public void EveryReferencedTempIsDeclared(string kernelName)
    {
        var unsupported = BackendCapabilities.GetUnsupported(
            Backend,
            KernelRegistry.GetRequiredCapabilities(kernelName));
        Skip.If(
            unsupported != BackendCapability.None,
            $"{Backend} does not support: {unsupported}");

        var result = _sourceHelper.GenerateBackendCode(
            KernelRegistry.Resolve(kernelName), Backend);
        var source = result.SourceCode;
        Assert.False(string.IsNullOrWhiteSpace(source));

        var undeclared = UndeclaredTemps(source);
        Assert.True(
            undeclared.Count == 0,
            $"{kernelName}: referenced temps never declared: " +
            string.Join(", ", undeclared));
    }

    /// <summary>Minimal form of VariantGemvPair4U2's loop+tail: a strided
    /// pair loop that exits early (<c>lp + Warp.Dimension &lt; nbPairs</c>)
    /// followed by a leftover-pair tail (<c>if (lp &lt; nbPairs)</c>) that
    /// indexes a cast view through expressions of the loop variable. The
    /// frontend places the tail's index/view computations in the loop
    /// header, so a structured <c>for</c> lowering must re-evaluate them
    /// after the loop — reading the in-loop assignment uses the
    /// pre-increment induction variable (stale by one step).</summary>
    private static void KernelLoopExitTail(
        Index1D index, int nbPairs,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<long, Stride1D.Dense> codePairs,
        ArrayView<float> output)
    {
        var lane = index.X;
        var v = 0.0f;
        var lp = lane;
        for (; lp + Warp.Dimension < nbPairs; lp += 2 * Warp.Dimension)
        {
            var inputVec = input.BaseView.Cast<Vector4>();
            var lp1 = lp + Warp.Dimension;
            var pv = lp * 4;
            var pv1 = lp1 * 4;
            var q0 = codePairs[lp];
            var p0 = codePairs[lp1];
            var a = inputVec[pv];
            var c = inputVec[pv + 1];
            var e = inputVec[pv + 2];
            var g = inputVec[pv + 3];
            var a1 = inputVec[pv1];
            var c1 = inputVec[pv1 + 1];
            var e1 = inputVec[pv1 + 2];
            var g1 = inputVec[pv1 + 3];
            v += q0 * (a.X + c.Y + e.Z + g.W)
                + p0 * (a1.X + c1.Y + e1.Z + g1.W);
        }
        if (lp < nbPairs)
        {
            var inputVec = input.BaseView.Cast<Vector4>();
            var pv = lp * 4;
            var q0 = codePairs[lp];
            var a = inputVec[pv];
            var c = inputVec[pv + 1];
            var e = inputVec[pv + 2];
            var g = inputVec[pv + 3];
            v += q0 * (a.X + c.Y + e.Z + g.W);
        }
        output[index] = v;
    }

    /// <summary>A variable first assigned inside a loop body and read after
    /// the loop sees the last executed iteration's value — which is only
    /// correct for values defined in body blocks. Header-defined values
    /// must be re-assigned after the loop (the header semantically runs
    /// once more on the exit edge with the final phi values). Loop-carried
    /// phi variables are exempt: they are initialized before the loop.</summary>
    [SkippableTheory]
    [InlineData(nameof(KernelLoopExitTail))]
    public void LoopExitReadsSeeHeaderValues(string kernelName)
    {
        var result = _sourceHelper.GenerateBackendCode(
            typeof(GeneratedSourceSanityTests).GetMethod(
                kernelName,
                System.Reflection.BindingFlags.NonPublic |
                System.Reflection.BindingFlags.Static)!,
            Backend);
        var source = result.SourceCode;
        Assert.False(string.IsNullOrWhiteSpace(source));

        var stale = StaleLoopTempReads(source);
        Assert.True(
            stale.Count == 0,
            $"{kernelName}: loop-body temps read after the loop without " +
            "re-assignment (stale by one update): " +
            string.Join(", ", stale));
    }

    private static readonly Regex s_reference =
        new(@"\b(tmp_\d+)\b", RegexOptions.Compiled);

    private static readonly Regex s_declaration =
        new(
            @"^\s*[\w:<>,\*&\s]+?\s+((?:tmp_\d+\s*(?:=[^,;]*)?\s*,\s*)*tmp_\d+)" +
            @"\s*(?:=[^;]*)?;",
            RegexOptions.Compiled | RegexOptions.Multiline);

    private static readonly Regex s_definition =
        new(@"\b(tmp_\d+)\s*=", RegexOptions.Compiled);

    private static readonly Regex s_assign =
        new(@"\b(tmp_\d+)\s*=(?!=)", RegexOptions.Compiled);

    /// <summary>
    /// Returns all tmp_N identifiers first assigned inside a for/while loop
    /// body that are read after the loop without being re-assigned there.
    /// Loop-carried phi variables are initialized before the loop, so their
    /// first assignment lies outside the region and they are exempt.
    /// </summary>
    private static List<string> StaleLoopTempReads(string source)
    {
        var lines = source.Split('\n');
        var regions = LoopRegions(lines);
        var stale = new List<string>();
        foreach (var (start, end) in regions)
        {
            var firstAssign = new Dictionary<string, int>();
            for (int i = 0; i < lines.Length; i++)
            {
                foreach (Match m in s_assign.Matches(lines[i]))
                {
                    var name = m.Groups[1].Value;
                    if (!firstAssign.ContainsKey(name))
                        firstAssign[name] = i;
                }
            }
            foreach (var (name, at) in firstAssign)
            {
                if (at <= start || at > end)
                    continue;
                var read = new Regex(@"\b" + name + @"\b");
                var reassign = new Regex(@"\b" + name + @"\s*=(?!=)");
                for (int i = end + 1; i < lines.Length; i++)
                {
                    if (!read.IsMatch(lines[i]))
                        continue;
                    // A re-assignment after the loop restores the
                    // exit-evaluation value; a read first is stale.
                    if (!reassign.IsMatch(lines[i]))
                        stale.Add(name);
                    break;
                }
            }
        }
        stale.Sort();
        return stale;
    }

    /// <summary>
    /// Returns the (openBraceLine, closeBraceLine) spans of all for/while
    /// loop bodies in the emitted source.
    /// </summary>
    private static List<(int Start, int End)> LoopRegions(string[] lines)
    {
        var regions = new List<(int, int)>();
        var braces = new Stack<int>();
        var loopOpens = new Stack<int>();
        bool pendingLoop = false;
        for (int i = 0; i < lines.Length; i++)
        {
            var trimmed = lines[i].TrimStart();
            if (trimmed.StartsWith("for (") ||
                trimmed.StartsWith("while ("))
                pendingLoop = true;
            foreach (var ch in trimmed)
            {
                if (ch == '{')
                {
                    braces.Push(i);
                    if (pendingLoop)
                    {
                        loopOpens.Push(i);
                        pendingLoop = false;
                    }
                }
                else if (ch == '}')
                {
                    var open = braces.Pop();
                    if (loopOpens.Count > 0 && loopOpens.Peek() == open)
                    {
                        loopOpens.Pop();
                        regions.Add((open, i));
                    }
                }
            }
        }
        return regions;
    }

    /// <summary>
    /// Returns all tmp_N identifiers that are read in the source but appear
    /// in no declaration statement and are never assigned.
    /// </summary>
    private static List<string> UndeclaredTemps(string source)
    {
        var referenced = new HashSet<string>();
        foreach (Match m in s_reference.Matches(source))
            referenced.Add(m.Groups[1].Value);

        var declared = new HashSet<string>();
        foreach (Match m in s_declaration.Matches(source))
            foreach (Match t in s_reference.Matches(m.Groups[1].Value))
                declared.Add(t.Groups[1].Value);
        foreach (Match m in s_definition.Matches(source))
            declared.Add(m.Groups[1].Value);

        var undeclared = new List<string>(referenced.Count);
        foreach (var name in referenced)
            if (!declared.Contains(name))
                undeclared.Add(name);
        undeclared.Sort(
            (a, b) => int.Parse(a[4..]).CompareTo(int.Parse(b[4..])));
        return undeclared;
    }
}
