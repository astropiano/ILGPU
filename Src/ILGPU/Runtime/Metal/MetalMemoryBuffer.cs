// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: MetalMemoryBuffer.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace ILGPU.Runtime.Metal;

/// <summary>
/// Represents a Metal GPU memory buffer backed by an MTLBuffer with shared
/// storage mode (unified memory on Apple Silicon).
/// </summary>
public sealed class MetalMemoryBuffer : MemoryBuffer
{
    /// <summary>
    /// Returns the native MTLBuffer handle.
    /// </summary>
    internal IntPtr MetalBuffer { get; private set; }

    /// <summary>
    /// A process-lifetime Objective-C global block that frees its pointer
    /// argument via <see cref="NativeMemory.AlignedFree"/> — installed as the
    /// MTLBuffer deallocator for buffers that own wrapped memory. Metal
    /// invokes it when the buffer's last reference (including in-flight GPU
    /// work) is released.
    /// </summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void BlockInvokeDelegate(
        IntPtr block, IntPtr pointer, nuint length);

    private static readonly BlockInvokeDelegate AlignedFreeInvoke =
        static (block, pointer, length) =>
        {
            unsafe { NativeMemory.AlignedFree(pointer.ToPointer()); }
        };

    private static readonly IntPtr AlignedFreeBlock = CreateAlignedFreeBlock();

    /// <summary>
    /// Builds a global-scope ObjC block (no captures, no copy/dispose
    /// helpers) wrapping <see cref="NativeMemory.AlignedFree"/>.
    /// </summary>
    private static unsafe IntPtr CreateAlignedFreeBlock()
    {
        var libSystem = NativeLibrary.Load("/usr/lib/libSystem.B.dylib");
        var blockClass = NativeLibrary.GetExport(
            libSystem, "_NSConcreteGlobalBlock");

        // Block layout: isa, flags|reserved, invoke, descriptor*
        var block = (void**)NativeMemory.AllocZeroed(4 * (nuint)sizeof(void*));
        var descriptor = (ulong*)NativeMemory.AllocZeroed(2 * sizeof(ulong));
        descriptor[1] = 4UL * (ulong)sizeof(void*); // block struct size

        block[0] = (void*)blockClass;
        // flags = 0 / reserved = 0 in block[1]
        block[2] = (void*)Marshal.GetFunctionPointerForDelegate(AlignedFreeInvoke);
        block[3] = descriptor;
        return (IntPtr)block;
    }

    /// <summary>
    /// Creates a new Metal memory buffer.
    /// </summary>
    /// <param name="accelerator">The parent Metal accelerator.</param>
    /// <param name="length">Number of elements.</param>
    /// <param name="elementSize">Size of each element in bytes.</param>
    internal MetalMemoryBuffer(
        MetalAccelerator accelerator,
        long length,
        int elementSize)
        : base(accelerator, length, elementSize)
    {
        if (LengthInBytes == 0)
        {
            MetalBuffer = IntPtr.Zero;
            NativePtr = IntPtr.Zero;
        }
        else
        {
            MetalBuffer = MetalAPI.NewBuffer(
                accelerator.DeviceHandle,
                (ulong)LengthInBytes,
                MetalResourceOptions.StorageModeShared);

            MetalException.ThrowIfNull(
                MetalBuffer,
                IntPtr.Zero,
                MetalError.BufferAllocationFailed,
                $"Failed to allocate Metal buffer of {LengthInBytes} bytes");

            // For shared storage mode, contents returns a CPU-accessible pointer
            // that is also accessible by the GPU (unified memory).
            NativePtr = MetalAPI.GetBufferContents(MetalBuffer);
        }

        if (accelerator.DefaultStream is MetalStream ms)
        {
            _createStream = ms;
            _createStreamSeq = ms.CommitSequence;
        }
    }

    /// <summary>
    /// The stream this buffer was allocated on and that stream's
    /// <see cref="MetalStream.CommitSequence"/> at the time. While the
    /// sequence is unchanged, no committed command buffer can reference this
    /// buffer — CPU copies then need no conservative stream drain.
    /// </summary>
    private MetalStream? _createStream;
    private long _createStreamSeq = -1;

    private void SyncIfPotentiallyInUse(AcceleratorStream stream)
    {
        if (stream is not MetalStream ms
            || !ReferenceEquals(ms, _createStream)
            || ms.CommitSequence != _createStreamSeq)
        {
            stream.Synchronize();
        }
    }

    /// <summary>
    /// Creates a Metal buffer that wraps existing page-aligned CPU memory via
    /// <c>newBufferWithBytesNoCopy:</c> — the data never crosses a copy. The
    /// backing pages are shared between CPU and GPU on unified-memory
    /// systems, so large uploads avoid the per-page fault cost of freshly
    /// allocated MTLBuffer storage.
    /// </summary>
    /// <param name="accelerator">The parent Metal accelerator.</param>
    /// <param name="length">Number of elements.</param>
    /// <param name="elementSize">Size of each element in bytes.</param>
    /// <param name="memory">Page-aligned pointer to the backing memory.</param>
    /// <param name="takeOwnership">
    /// When true, the buffer frees <paramref name="memory"/> via
    /// <see cref="NativeMemory.AlignedFree"/> on disposal.
    /// </param>
    internal unsafe MetalMemoryBuffer(
        MetalAccelerator accelerator,
        long length,
        int elementSize,
        void* memory,
        bool takeOwnership)
        : base(accelerator, length, elementSize)
    {
        if (LengthInBytes == 0)
        {
            MetalBuffer = IntPtr.Zero;
            NativePtr = IntPtr.Zero;
            return;
        }

        MetalBuffer = MetalAPI.NewBufferNoCopy(
            accelerator.DeviceHandle,
            memory,
            (ulong)LengthInBytes,
            MetalResourceOptions.StorageModeShared,
            takeOwnership ? AlignedFreeBlock : IntPtr.Zero);

        MetalException.ThrowIfNull(
            MetalBuffer,
            IntPtr.Zero,
            MetalError.BufferAllocationFailed,
            $"Failed to wrap {LengthInBytes} bytes as a Metal buffer");

        NativePtr = MetalAPI.GetBufferContents(MetalBuffer);

        if (accelerator.DefaultStream is MetalStream ms)
        {
            _createStream = ms;
            _createStreamSeq = ms.CommitSequence;
        }
    }

    /// <summary>
    /// Resolves an <see cref="IArrayView"/> to its underlying MTLBuffer handle
    /// and byte offset. Used by generated Metal launcher code to convert
    /// ArrayView parameters into the (buffer, offset) pair required by
    /// <c>[encoder setBuffer:offset:atIndex:]</c>.
    /// </summary>
    /// <param name="view">The array view whose underlying buffer to resolve.</param>
    /// <param name="effectivePtr">
    /// The effective address of the view (from ViewImplementation.Ptr),
    /// used to compute the byte offset within the buffer.
    /// </param>
    /// <param name="mtlBuffer">The MTLBuffer handle that backs the view.</param>
    /// <param name="byteOffset">Byte offset from the start of the buffer.</param>
    public static void ResolveView(
        IArrayView view,
        IntPtr effectivePtr,
        out IntPtr mtlBuffer,
        out ulong byteOffset)
    {
        var metalBuf = (MetalMemoryBuffer)view.Buffer;
        mtlBuffer = metalBuf.MetalBuffer;
        byteOffset = (ulong)((nint)effectivePtr - (nint)metalBuf.NativePtr);
    }

    /// <inheritdoc/>
    protected internal override unsafe void MemSet(
        AcceleratorStream stream,
        byte value,
        in ArrayView<byte> targetView)
    {
        if (targetView.Length == 0)
            return;

        // Synchronize only if submitted work could reference this buffer.
        SyncIfPotentiallyInUse(stream);

        var ptr = targetView.LoadEffectiveAddressAsPtr();
        Unsafe.InitBlock(
            ref Unsafe.AsRef<byte>(ptr.ToPointer()),
            value,
            (uint)targetView.Length);
    }

    /// <inheritdoc/>
    protected internal override unsafe void CopyTo(
        AcceleratorStream stream,
        in ArrayView<byte> sourceView,
        in ArrayView<byte> targetView)
    {
        if (sourceView.Length == 0)
            return;

        // Synchronize only if submitted work could reference this buffer.
        SyncIfPotentiallyInUse(stream);

        var src = sourceView.LoadEffectiveAddressAsPtr();
        var dst = targetView.LoadEffectiveAddressAsPtr();
        Unsafe.CopyBlock(
            ref Unsafe.AsRef<byte>(dst.ToPointer()),
            ref Unsafe.AsRef<byte>(src.ToPointer()),
            (uint)sourceView.Length);
    }

    /// <inheritdoc/>
    protected internal override unsafe void CopyFrom(
        AcceleratorStream stream,
        in ArrayView<byte> sourceView,
        in ArrayView<byte> targetView)
    {
        if (sourceView.Length == 0)
            return;

        // Synchronize only if submitted work could reference this buffer.
        SyncIfPotentiallyInUse(stream);

        var src = sourceView.LoadEffectiveAddressAsPtr();
        var dst = targetView.LoadEffectiveAddressAsPtr();
        Unsafe.CopyBlock(
            ref Unsafe.AsRef<byte>(dst.ToPointer()),
            ref Unsafe.AsRef<byte>(src.ToPointer()),
            (uint)sourceView.Length);
    }

    /// <inheritdoc/>
    protected override void DisposeAcceleratorObject(bool disposing)
    {
        if (MetalBuffer != IntPtr.Zero)
        {
            // Owned wrapped memory is released through the MTLBuffer's
            // deallocator block, which Metal invokes once no GPU work can
            // still read the pages — no CPU-side sync is needed here.
            MetalAPI.Release(MetalBuffer);
            MetalBuffer = IntPtr.Zero;
            NativePtr = IntPtr.Zero;
        }
    }
}
