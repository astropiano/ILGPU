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

    private void Run(string name)
    {
        var helper = new CompilationHelper(BackendType.Metal);
        var result = helper.GenerateBackendCode(
            typeof(ViewCastVector4Repro).GetMethod(
                name, BindingFlags.NonPublic | BindingFlags.Static)!,
            BackendType.Metal);
        output.WriteLine(result.SourceCode);
        System.IO.File.WriteAllText("/tmp/viewcast-gen.metal", result.SourceCode);
        Assert.False(string.IsNullOrWhiteSpace(result.SourceCode));
    }

    [SkippableFact] public void CastVector4ViewHelper_Metal() => Run(nameof(KernelViewHelper));
}
