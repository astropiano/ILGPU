using ILGPUC;
using ILGPU;
using ILGPU.Runtime;
using ILGPUC.Backends;
using ILGPUC.Tests.Framework;
using System.Numerics;
using System.Reflection;
using Xunit;
using Xunit.Abstractions;

namespace ILGPUC.Tests.NonKernelTests;

public sealed class ViewCastVector4Repro(ITestOutputHelper output)
{
    private static float Dot(
        ArrayView<Vector4> a, ArrayView<Vector4> b, int i)
    {
        var va = a[i]; var vb = b[i];
        return va.X * vb.X + va.Y * vb.Y + va.Z * vb.Z + va.W * vb.W;
    }

    private static void KernelViewHelper(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> x,
        ArrayView1D<float, Stride1D.Dense> y,
        ArrayView<float> output)
    {
        var xv = x.BaseView.Cast<Vector4>();
        var yv = y.BaseView.Cast<Vector4>();
        float sum = 0;
        for (int i = 0; i < xv.Length; ++i)
            sum += Dot(xv, yv, i);
        output[index] = sum;
    }

    private static void KernelHoistedCast(
        Index1D index,
        int inner,
        ArrayView1D<float, Stride1D.Dense> codes,
        ArrayView1D<long, Stride1D.Dense> scales,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView<float> output)
    {
        var inputVec = input.BaseView.Cast<Vector4>();
        var codesVec = codes.BaseView.Cast<Vector4>();
        float acc = 0;
        for (int j = 0; j < inner >> 2; ++j)
        {
            var iv = inputVec[j];
            var cv = codesVec[j];
            acc += iv.X * cv.X + iv.Y * cv.Y + iv.Z * cv.Z + iv.W * cv.W;
            acc += scales[j] * 0.5f;
        }
        output[index] = acc;
    }

    private static float DotQ4Dot(long pair, Vector4 a, Vector4 c, Vector4 e, Vector4 g)
    {
        var lo = (int)pair;
        var hi = (int)(pair >> 32);
        var dotLo =
            a.X * (lo & 15) + a.Z * ((lo >> 8) & 15) +
            c.X * ((lo >> 16) & 15) + c.Z * ((lo >> 24) & 15) +
            e.X * (hi & 15) + e.Z * ((hi >> 8) & 15) +
            g.X * ((hi >> 16) & 15) + g.Z * ((hi >> 24) & 15);
        var dotHi =
            a.Y * ((lo >> 4) & 15) + a.W * ((lo >> 12) & 15) +
            c.Y * ((lo >> 20) & 15) + c.W * ((lo >> 28) & 15) +
            e.Y * ((hi >> 4) & 15) + e.W * ((hi >> 12) & 15) +
            g.Y * ((hi >> 20) & 15) + g.W * ((hi >> 28) & 15);
        return dotLo + dotHi;
    }

    private static float HalfExpand(int h)
    {
        var f = Interop.IntAsFloat((uint)((h & 0x7FFF) << 13)) * 5.192296858534828e33f;
        return (h & 0x8000) != 0 ? -f : f;
    }

    private static void KernelPair4Verbatim(
        Index1D index, int inner, int columns, int blockSize, int columnStride,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<long, Stride1D.Dense> codePairs,
        ArrayView1D<ushort, Stride1D.Dense> scales,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output)
    {
        var group = index.X / Warp.Dimension;
        var lane = index.X - group * Warp.Dimension;
        var column0 = group * 4;
        var wordsPerBlock = blockSize / 8;
        var blocksPerColumn = columnStride / blockSize;
        var pairsPerColumn = columnStride >> 4;
        var nbPairs = inner / blockSize * wordsPerBlock >> 1;
        var pairBase = column0 * pairsPerColumn;
        var has1 = column0 + 1 < columns;
        var has2 = column0 + 2 < columns;
        var has3 = column0 + 3 < columns;
        var pbStep = 2 * Warp.Dimension / wordsPerBlock;
        var pb0 = column0 * blocksPerColumn + lane * 2 / wordsPerBlock;
        var pb1 = pb0 + blocksPerColumn;
        var pb2 = pb1 + blocksPerColumn;
        var pb3 = pb2 + blocksPerColumn;
        var v0 = 0.0f;
        var v1 = 0.0f;
        var v2 = 0.0f;
        var v3 = 0.0f;
        for (var lp = lane; lp < nbPairs; lp += Warp.Dimension)
        {
            var inputVec = input.BaseView.Cast<Vector4>();
            var pv = lp * 4;
            var q0 = codePairs[pairBase + lp];
            var q1 = has1 ? codePairs[pairBase + pairsPerColumn + lp] : 0L;
            var q2 = has2 ? codePairs[pairBase + pairsPerColumn * 2 + lp] : 0L;
            var q3 = has3 ? codePairs[pairBase + pairsPerColumn * 3 + lp] : 0L;
            var a = inputVec[pv];
            var c = inputVec[pv + 1];
            var e = inputVec[pv + 2];
            var g = inputVec[pv + 3];
            var xs =
                (a.X + a.Y + a.Z + a.W) + (c.X + c.Y + c.Z + c.W) +
                (e.X + e.Y + e.Z + e.W) + (g.X + g.Y + g.Z + g.W);
            var s0 = HalfExpand(scales[pb0]);
            v0 += s0 * (DotQ4Dot(q0, a, c, e, g) - 8f * xs);
            if (has1)
            {
                var s1 = HalfExpand(scales[pb1]);
                v1 += s1 * (DotQ4Dot(q1, a, c, e, g) - 8f * xs);
            }
            if (has2)
            {
                var s2 = HalfExpand(scales[pb2]);
                v2 += s2 * (DotQ4Dot(q2, a, c, e, g) - 8f * xs);
            }
            if (has3)
            {
                var s3 = HalfExpand(scales[pb3]);
                v3 += s3 * (DotQ4Dot(q3, a, c, e, g) - 8f * xs);
            }
            pb0 += pbStep;
            pb1 += pbStep;
            pb2 += pbStep;
            pb3 += pbStep;
        }
        v0 = Warp.AllReduce(v0, (a, b) => a + b);
        v1 = Warp.AllReduce(v1, (a, b) => a + b);
        v2 = Warp.AllReduce(v2, (a, b) => a + b);
        v3 = Warp.AllReduce(v3, (a, b) => a + b);
        if (lane == 0)
        {
            output[column0] = bias[column0] + v0;
            if (has1) output[column0 + 1] = bias[column0 + 1] + v1;
            if (has2) output[column0 + 2] = bias[column0 + 2] + v2;
            if (has3) output[column0 + 3] = bias[column0 + 3] + v3;
        }
    }

    private static void KernelPair4Hoisted(
        Index1D index, int inner, int columns, int blockSize, int columnStride,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<long, Stride1D.Dense> codePairs,
        ArrayView1D<ushort, Stride1D.Dense> scales,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output)
    {
        var group = index.X / Warp.Dimension;
        var lane = index.X - group * Warp.Dimension;
        var column0 = group * 4;
        var wordsPerBlock = blockSize / 8;
        var blocksPerColumn = columnStride / blockSize;
        var pairsPerColumn = columnStride >> 4;
        var nbPairs = inner / blockSize * wordsPerBlock >> 1;
        var pairBase = column0 * pairsPerColumn;
        var has1 = column0 + 1 < columns;
        var has2 = column0 + 2 < columns;
        var has3 = column0 + 3 < columns;
        var pbStep = 2 * Warp.Dimension / wordsPerBlock;
        var pb0 = column0 * blocksPerColumn + lane * 2 / wordsPerBlock;
        var pb1 = pb0 + blocksPerColumn;
        var pb2 = pb1 + blocksPerColumn;
        var pb3 = pb2 + blocksPerColumn;
        var inputVec = input.BaseView.Cast<Vector4>();
        var v0 = 0.0f;
        var v1 = 0.0f;
        var v2 = 0.0f;
        var v3 = 0.0f;
        for (var lp = lane; lp < nbPairs; lp += Warp.Dimension)
        {
            var pv = lp * 4;
            var q0 = codePairs[pairBase + lp];
            var q1 = has1 ? codePairs[pairBase + pairsPerColumn + lp] : 0L;
            var q2 = has2 ? codePairs[pairBase + pairsPerColumn * 2 + lp] : 0L;
            var q3 = has3 ? codePairs[pairBase + pairsPerColumn * 3 + lp] : 0L;
            var a = inputVec[pv];
            var c = inputVec[pv + 1];
            var e = inputVec[pv + 2];
            var g = inputVec[pv + 3];
            var xs =
                (a.X + a.Y + a.Z + a.W) + (c.X + c.Y + c.Z + c.W) +
                (e.X + e.Y + e.Z + e.W) + (g.X + g.Y + g.Z + g.W);
            var s0 = HalfExpand(scales[pb0]);
            v0 += s0 * (DotQ4Dot(q0, a, c, e, g) - 8f * xs);
            if (has1)
            {
                var s1 = HalfExpand(scales[pb1]);
                v1 += s1 * (DotQ4Dot(q1, a, c, e, g) - 8f * xs);
            }
            if (has2)
            {
                var s2 = HalfExpand(scales[pb2]);
                v2 += s2 * (DotQ4Dot(q2, a, c, e, g) - 8f * xs);
            }
            if (has3)
            {
                var s3 = HalfExpand(scales[pb3]);
                v3 += s3 * (DotQ4Dot(q3, a, c, e, g) - 8f * xs);
            }
            pb0 += pbStep;
            pb1 += pbStep;
            pb2 += pbStep;
            pb3 += pbStep;
        }
        v0 = Warp.AllReduce(v0, (a, b) => a + b);
        v1 = Warp.AllReduce(v1, (a, b) => a + b);
        v2 = Warp.AllReduce(v2, (a, b) => a + b);
        v3 = Warp.AllReduce(v3, (a, b) => a + b);
        if (lane == 0)
        {
            output[column0] = bias[column0] + v0;
            if (has1) output[column0 + 1] = bias[column0 + 1] + v1;
            if (has2) output[column0 + 2] = bias[column0 + 2] + v2;
            if (has3) output[column0 + 3] = bias[column0 + 3] + v3;
        }
    }

    /// <summary>Minimal form of VariantGemvPair8's inner j-loop: several
    /// loop-carried accumulators updated under an if/else select chain on
    /// the induction variable. Miscompiled to rel-error=1.0 output
    /// (one accumulator dropped its update) while reporting 400+ GB/s.</summary>
    private static void KernelSelectAccum(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> x,
        ArrayView<float> output)
    {
        var v0 = 0.0f;
        var v1 = 0.0f;
        var v2 = 0.0f;
        var v3 = 0.0f;
        for (var i = 0; i < 4; i++)
        {
            var d = x[index * 4 + i];
            if (i == 0) v0 += d;
            else if (i == 1) v1 += d;
            else if (i == 2) v2 += d;
            else v3 += d;
        }
        output[index * 4] = v0;
        output[index * 4 + 1] = v1;
        output[index * 4 + 2] = v2;
        output[index * 4 + 3] = v3;
    }

    /// <summary>Nested form matching VariantGemvPair8 exactly: the select
    /// chain lives in an inner loop whose condition reads a uniform
    /// parameter (columns) combined with the induction variable.</summary>
    private static void KernelSelectAccumNested(
        Index1D index, int columns,
        ArrayView1D<float, Stride1D.Dense> x,
        ArrayView<float> output)
    {
        var column0 = index.X * 4;
        var v0 = 0.0f;
        var v1 = 0.0f;
        var v2 = 0.0f;
        var v3 = 0.0f;
        for (var lp = 0; lp < 8; lp++)
        {
            for (var j = 0; j < 4; j++)
            {
                if (column0 + j < columns)
                {
                    var d = x[lp * 4 + j];
                    if (j == 0) v0 += d;
                    else if (j == 1) v1 += d;
                    else if (j == 2) v2 += d;
                    else v3 += d;
                }
            }
        }
        if (index.X == 0)
        {
            output[0] = v0;
            output[1] = v1;
            output[2] = v2;
            output[3] = v3;
        }
    }

    private static void KernelVector4Ctor(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> x,
        ArrayView<float> output)
    {
        var v = x.BaseView.Cast<Vector4>();
        var e = v[index.X];
        var scaled = new Vector4(e.X * 2, e.Y * 2, e.Z * 2, e.W * 2);
        output[index] = scaled.X + scaled.Y + scaled.Z + scaled.W;
    }

    private void Run(string name, OptimizationLevel opt = OptimizationLevel.O1)
    {
        var helper = new CompilationHelper(BackendType.Metal);
        var result = helper.GenerateBackendCode(
            typeof(ViewCastVector4Repro).GetMethod(
                name, BindingFlags.NonPublic | BindingFlags.Static)!,
            BackendType.Metal,
            new CompilationProperties { OptimizationLevel = opt });
        output.WriteLine(result.SourceCode);
        System.IO.File.WriteAllText("/tmp/viewcast-gen.metal", result.SourceCode);
        Assert.False(string.IsNullOrWhiteSpace(result.SourceCode));
    }

    [SkippableFact] public void CastVector4ViewHelper_Metal() => Run(nameof(KernelViewHelper));
    [SkippableFact] public void CastVector4Hoisted_Metal() => Run(nameof(KernelHoistedCast));
    [SkippableFact] public void Pair4Verbatim_Metal() => Run(nameof(KernelPair4Verbatim));
    [SkippableFact] public void Pair4VerbatimO0_Metal() => Run(nameof(KernelPair4Verbatim), OptimizationLevel.O0);
    [SkippableFact] public void Pair4VerbatimO2_Metal() => Run(nameof(KernelPair4Verbatim), OptimizationLevel.O2);
    [SkippableFact] public void Pair4Hoisted_Metal() => Run(nameof(KernelPair4Hoisted));
    [SkippableFact] public void Pair4HoistedO2_Metal() => Run(nameof(KernelPair4Hoisted), OptimizationLevel.O2);
    [SkippableFact] public void Vector4Ctor_Metal() => Run(nameof(KernelVector4Ctor));
    [SkippableFact] public void SelectAccum_Metal() => Run(nameof(KernelSelectAccum));
    [SkippableFact] public void SelectAccumO2_Metal() => Run(nameof(KernelSelectAccum), OptimizationLevel.O2);
    [SkippableFact] public void SelectAccumNested_Metal() => Run(nameof(KernelSelectAccumNested));
    [SkippableFact] public void SelectAccumNestedO2_Metal() => Run(nameof(KernelSelectAccumNested), OptimizationLevel.O2);
}
