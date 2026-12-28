// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: MetalStream.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using System.Diagnostics.CodeAnalysis;

namespace ILGPU.Runtime.Metal;

/// <summary>
/// Represents a Metal command queue stream for compute dispatch.
/// Each stream owns a command queue. Command buffers are created transiently
/// per operation and tracked for synchronization.
/// </summary>
[SuppressMessage(
    "Naming",
    "CA1711:Identifiers should not have incorrect suffix",
    Justification = "Matches base class AcceleratorStream naming convention.")]
public sealed class MetalStream : AcceleratorStream
{
    /// <summary>
    /// Whether this stream is responsible for releasing the command queue.
    /// </summary>
    private readonly bool _responsibleForHandle;

    /// <summary>
    /// The last committed command buffer, tracked for synchronization.
    /// </summary>
    private IntPtr _lastCommandBuffer;

    /// <summary>
    /// Probe buffers retained for per-buffer GPU-time logging — every
    /// committed buffer lands here (in submission order) and is logged +
    /// released at the next <see cref="Synchronize"/>. Probe-only;
    /// <see cref="_gpuTimeProbe"/> gates both ends.
    /// </summary>
    private readonly System.Collections.Generic.Queue<(long Seq, IntPtr Buffer)>
        _gpuTimeBuffers = new();
    private long _gpuTimeSeq;

    /// <summary>
    /// The open command buffer accumulating kernel launches while a batch
    /// scope is active. Created on first launch, committed when the outermost
    /// batch ends or a synchronization point flushes it.
    /// </summary>
    private IntPtr _pendingCommandBuffer;

    /// <summary>
    /// Nesting depth of active <see cref="BeginBatch"/> scopes.
    /// </summary>
    private int _batchDepth;

    /// <summary>
    /// The open compute command encoder accumulating kernel dispatches on
    /// <see cref="_pendingCommandBuffer"/> while a batch scope is active.
    /// Sharing one encoder across launches saves the per-launch
    /// encoder-creation and endEncoding cost — the dominant CPU-side
    /// overhead for many-small-kernel workloads. Metal has no other encoder
    /// kinds in this backend (copies are memcpy on shared-mode buffers), so
    /// no other encoder ever interleaves on the pending buffer.
    /// </summary>
    private IntPtr _pendingEncoder;

    /// <summary>
    /// Launches that hold <see cref="_pendingCommandBuffer"/> and have not
    /// reached their commit call yet. A flush waits for all of them:
    /// committing the buffer while a launch is still between
    /// <see cref="CreateCommandBuffer"/> and <see cref="CommitCommandBuffer"/>
    /// ends the shared encoder underneath it (silently dropping the kernel)
    /// and lets the launch's own commit run against an already-committed
    /// buffer (a Metal validation crash).
    /// </summary>
    private int _pendingInflight;

    /// <summary>
    /// Lock for synchronization operations.
    /// </summary>
    private readonly object _syncLock = new();

    /// <summary>
    /// Creates a new Metal stream from an existing command queue.
    /// </summary>
    /// <param name="accelerator">The parent accelerator.</param>
    /// <param name="commandQueue">The command queue handle.</param>
    /// <param name="responsible">
    /// Whether this stream owns the command queue handle.
    /// </param>
    internal MetalStream(
        Accelerator accelerator,
        IntPtr commandQueue,
        bool responsible)
        : base(accelerator, AcceleratorStreamFlags.None)
    {
        CommandQueue = commandQueue;
        _responsibleForHandle = responsible;
    }

    /// <summary>
    /// Creates a new Metal stream by creating a new command queue.
    /// </summary>
    /// <param name="accelerator">The parent Metal accelerator.</param>
    /// <param name="flags">Stream creation flags.</param>
    internal MetalStream(
        MetalAccelerator accelerator,
        AcceleratorStreamFlags flags)
        : base(accelerator, flags)
    {
        CommandQueue = MetalAPI.NewCommandQueue(accelerator.DeviceHandle);
        MetalException.ThrowIfNull(
            CommandQueue,
            IntPtr.Zero,
            MetalError.CommandQueueCreationFailed,
            "Failed to create Metal command queue for stream");
        _responsibleForHandle = true;
    }

    /// <summary>
    /// Returns the Metal command queue handle.
    /// </summary>
    internal IntPtr CommandQueue { get; private set; }

    /// <summary>
    /// Defers command-buffer commits until the returned scope is disposed:
    /// every <see cref="CreateCommandBuffer"/> inside the scope returns one
    /// shared buffer that accumulates kernel launches, cutting per-launch
    /// queue submission overhead. Nested scopes are counted; the outermost
    /// dispose commits asynchronously. Synchronization points still flush
    /// and wait, so buffered reads stay correct.
    /// </summary>
    /// <returns>A scope ending the batch on dispose.</returns>
    public IDisposable BeginBatch()
    {
        lock (_syncLock)
            _batchDepth++;
        return new BatchScope(this);
    }

    /// <summary>
    /// Creates a new command buffer from this stream's command queue, or the
    /// shared pending buffer while a <see cref="BeginBatch"/> scope is active.
    /// </summary>
    /// <returns>Handle to the command buffer to encode into.</returns>
    public IntPtr CreateCommandBuffer()
    {
        lock (_syncLock)
        {
            if (_batchDepth == 0)
                return MetalAPI.NewCommandBuffer(CommandQueue);

            if (_pendingCommandBuffer == IntPtr.Zero)
            {
                _pendingCommandBuffer = MetalAPI.NewCommandBuffer(CommandQueue);
                MetalAPI.Retain(_pendingCommandBuffer);
            }
            _pendingInflight++;
            return _pendingCommandBuffer;
        }
    }

    /// <summary>
    /// Monotonic count of command buffers committed on this stream. A buffer
    /// that records this value at creation can tell whether ANY submitted
    /// work could possibly reference it — used to skip conservative syncs.
    /// </summary>
    internal long CommitSequence;


    /// <summary>
    /// Returns a compute command encoder for a kernel launch on
    /// <paramref name="commandBuffer"/>: while a <see cref="BeginBatch"/>
    /// scope is active, the shared encoder on the pending command buffer —
    /// otherwise a fresh encoder. Pair with
    /// <see cref="ReleaseComputeEncoder"/>: batch launches leave the shared
    /// encoder open so the next dispatch can rebind into it.
    /// </summary>
    /// <param name="commandBuffer">
    /// The command buffer the launch was issued on (from
    /// <see cref="CreateCommandBuffer"/>).
    /// </param>
    /// <returns>Handle to the compute command encoder to encode into.</returns>
    public IntPtr AcquireComputeEncoder(IntPtr commandBuffer)
    {
        lock (_syncLock)
        {
            if (_batchDepth > 0 && commandBuffer == _pendingCommandBuffer)
            {
                if (_pendingEncoder == IntPtr.Zero)
                    _pendingEncoder =
                        MetalAPI.NewComputeCommandEncoder(commandBuffer);
                return _pendingEncoder;
            }
            return MetalAPI.NewComputeCommandEncoder(commandBuffer);
        }
    }

    /// <summary>
    /// Finishes a launch's encoding: ends the encoder unless it is the shared
    /// batch encoder, which stays open for the next launch and is ended when
    /// the pending command buffer is flushed.
    /// </summary>
    public void ReleaseComputeEncoder(IntPtr encoder)
    {
        lock (_syncLock)
        {
            if (_batchDepth > 0 && encoder == _pendingEncoder)
                return;
        }
        MetalAPI.EndEncoding(encoder);
    }

    /// <summary>
    /// Commits a command buffer for execution and tracks it for synchronization.
    /// </summary>
    /// <param name="commandBuffer">The command buffer to commit.</param>
    public void CommitCommandBuffer(IntPtr commandBuffer)
    {
        lock (_syncLock)
        {
            // A buffer handed out as the pending batch buffer is never
            // committed by its holder: the batch end or the next sync point
            // commits it. The holder only reports it is done encoding so a
            // waiting flush can proceed. This check must not require
            // _batchDepth > 0 — a straggler can arrive while the flush that
            // ended the batch is still waiting for it.
            if (commandBuffer == _pendingCommandBuffer)
            {
                _pendingInflight--;
                System.Threading.Monitor.PulseAll(_syncLock);
                return;
            }

            // Release the previous tracked command buffer.
            if (_lastCommandBuffer != IntPtr.Zero)
                MetalAPI.Release(_lastCommandBuffer);

            // Retain and track the new one before committing.
            MetalAPI.Retain(commandBuffer);
            _lastCommandBuffer = commandBuffer;
            CommitSequence++;
            if (_gpuTimeProbe)
            {
                MetalAPI.Retain(commandBuffer);
                _gpuTimeBuffers.Enqueue((_gpuTimeSeq++, commandBuffer));
            }
        }

        MetalAPI.Commit(commandBuffer);
    }

    /// <summary>
    /// Commits a command buffer and waits for it to complete (synchronous).
    /// </summary>
    /// <param name="commandBuffer">The command buffer to commit and wait on.</param>
    internal void CommitAndWait(IntPtr commandBuffer)
    {
        lock (_syncLock)
        {
            if (commandBuffer == _pendingCommandBuffer)
            {
                _pendingInflight--;
                System.Threading.Monitor.PulseAll(_syncLock);
                FlushPending_Locked(waitForCompletion: true);
                return;
            }

            CommitSequence++;
            MetalAPI.Commit(commandBuffer);
            MetalAPI.WaitUntilCompleted(commandBuffer);
            LogGpuTime(commandBuffer);

            // The last tracked buffer is no longer needed since we just
            // synchronized past it.
            if (_lastCommandBuffer != IntPtr.Zero)
            {
                MetalAPI.Release(_lastCommandBuffer);
                _lastCommandBuffer = IntPtr.Zero;
            }
        }
    }

    /// <inheritdoc/>
    public override void Synchronize()
    {
        lock (_syncLock)
        {
            FlushPending_Locked(waitForCompletion: true);
            if (_lastCommandBuffer != IntPtr.Zero)
            {
                MetalAPI.WaitUntilCompleted(_lastCommandBuffer);
                LogGpuTime(_lastCommandBuffer);
                MetalAPI.Release(_lastCommandBuffer);
                _lastCommandBuffer = IntPtr.Zero;
            }
            while (_gpuTimeBuffers.Count > 0)
            {
                var (seq, buffer) = _gpuTimeBuffers.Dequeue();
                Console.Error.WriteLine(
                    $"AXN_GPU_TIME buf={seq} ms={MetalAPI.GpuTimeSeconds(buffer) * 1000.0:F3}");
                MetalAPI.Release(buffer);
            }
        }
    }

    private static readonly bool _gpuTimeProbe =
        Environment.GetEnvironmentVariable("AXN_GPU_TIME") == "1";

    private static void LogGpuTime(IntPtr commandBuffer)
    {
        if (_gpuTimeProbe)
            Console.Error.WriteLine(
                $"AXN_GPU_TIME ms={MetalAPI.GpuTimeSeconds(commandBuffer) * 1000.0:F3}");
    }

    /// <summary>
    /// Commits the pending batch buffer (if any). Optionally waits for it —
    /// EndBatch only schedules the work; sync points wait.
    /// </summary>
    private void FlushPending_Locked(bool waitForCompletion)
    {
        // Wait for launches that grabbed the pending buffer but have not
        // reached their commit call yet — committing now would end the
        // shared encoder underneath them and double-commit the buffer when
        // they finish. Monitor.Wait releases _syncLock while waiting, so a
        // straggler's CommitCommandBuffer can still decrement.
        while (_pendingInflight > 0)
            System.Threading.Monitor.Wait(_syncLock);

        if (_pendingEncoder != IntPtr.Zero)
        {
            MetalAPI.EndEncoding(_pendingEncoder);
            _pendingEncoder = IntPtr.Zero;
        }
        if (_pendingCommandBuffer == IntPtr.Zero)
            return;

        CommitSequence++;
        MetalAPI.Commit(_pendingCommandBuffer);
        if (waitForCompletion)
        {
            MetalAPI.WaitUntilCompleted(_pendingCommandBuffer);
            LogGpuTime(_pendingCommandBuffer);
            MetalAPI.Release(_pendingCommandBuffer);
        }
        else
        {
            // Keep tracking the in-flight buffer so a later Synchronize
            // still waits for the batch that was just scheduled.
            if (_lastCommandBuffer != IntPtr.Zero)
                MetalAPI.Release(_lastCommandBuffer);
            _lastCommandBuffer = _pendingCommandBuffer;
        }
        _pendingCommandBuffer = IntPtr.Zero;
    }

    /// <summary>
    /// Ends a <see cref="BeginBatch"/> scope; the outermost one schedules the
    /// accumulated work without blocking.
    /// </summary>
    private void EndBatch()
    {
        lock (_syncLock)
        {
            if (--_batchDepth == 0)
                FlushPending_Locked(waitForCompletion: false);
        }
    }

    private sealed class BatchScope(MetalStream stream) : IDisposable
    {
        public void Dispose() => stream.EndBatch();
    }

    /// <inheritdoc/>
    protected override ProfilingMarker AddProfilingMarkerInternal() =>
        new MetalProfilingMarker(Accelerator!);

    /// <inheritdoc/>
    protected override void DisposeAcceleratorObject(bool disposing)
    {
        Synchronize();

        if (_responsibleForHandle && CommandQueue != IntPtr.Zero)
        {
            MetalAPI.Release(CommandQueue);
            CommandQueue = IntPtr.Zero;
        }
    }
}
