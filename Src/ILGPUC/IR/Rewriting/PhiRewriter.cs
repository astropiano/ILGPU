// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: PhiRewriter.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Util;
using ILGPUC.IR.BasicBlockValues;
using ILGPUC.IR.BasicBlockValues.Construction;
using ILGPUC.IR.MethodValues;
using ILGPUC.IR.ModuleValues;
using System.Runtime.CompilerServices;

namespace ILGPUC.IR.Rewriting;

/// <summary>
/// Represents a method-based rewriter.
/// </summary>
interface IMethodPhiRewriter : IRewriter
{
    /// <summary>
    /// Maps an old phi value to a new one.
    /// </summary>
    /// <param name="oldPhi">The old value to map to a new one.</param>
    /// <param name="newValue">The new value to map to.</param>
    void Map(PhiValue oldPhi, Value? newValue);

    /// <summary>
    /// Called before resolving a phi's arguments. Sets the demand context
    /// to the phi's block so that side-effect values created during
    /// argument resolution are not orphaned by nested isolation.
    /// </summary>
    /// <param name="phiBlock">The phi's owning block.</param>
    void BeginPhiWiring(BasicBlock phiBlock);

    /// <summary>
    /// Called after a phi's arguments are resolved and sealed.
    /// </summary>
    void EndPhiWiring();

    /// <summary>
    /// Reconciles a resolved phi argument to the placeholder's declared type
    /// (e.g., when a converter specialized the argument's type) so the
    /// placeholder can be wired with a matching argument. Returns the
    /// reconciled value, or null when no reconciliation applies.
    /// </summary>
    /// <param name="placeholder">The phi being wired.</param>
    /// <param name="argument">The resolved argument value.</param>
    /// <returns>The reconciled argument (if any).</returns>
    Value? ReconcilePhiArgument(PhiValue placeholder, Value argument);
}

/// <summary>
/// A nested phi rewriter in the scope of a method.
/// </summary>
/// <param name="capacity">The phi capacity.</param>
struct PhiRewriter(int capacity)
{
    private InlineList<(PhiValue Value, PhiValue.Builder Builder)> _phiValues =
        InlineList<(PhiValue, PhiValue.Builder)>.Create(capacity);

    /// <summary>
    /// Processes the given block.
    /// </summary>
    /// <typeparam name="TRewriter">The rewriter type.</typeparam>
    /// <param name="rewriter">The method rewriter to use.</param>
    /// <param name="builder">The new block builder.</param>
    /// <param name="basicBlock">The old block.</param>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void ProcessBlock<TRewriter>(
        in TRewriter rewriter,
        BasicBlockBuilder builder,
        BasicBlock basicBlock)
        where TRewriter : IMethodPhiRewriter
    {
        rewriter.Generation.ValidateGeneration(builder);
        rewriter.Generation.ValidateCurrentOrPreviousGeneration(basicBlock);

        foreach (BasicBlockValue value in basicBlock)
        {
            // Phis with no sources are dead input (e.g. orphaned
            // placeholders leaking in from an earlier transform) — a phi
            // without in-edges has no defined value, so don't re-create it.
            if (value is not PhiValue phiValue ||
                phiValue.Sources.Count == 0 ||
                rewriter.IsReplacedOrRemoved(value))
            {
                continue;
            }

            // Create a new remapped phi value-builder to ensure proper wiring
            var newPhi = builder.CreatePhi(
                phiValue.Location,
                rewriter.RewriteAs<TypeValue>(phiValue.Type),
                phiValue.NumArguments);
            rewriter.Map(phiValue, newPhi.PhiValue);
            _phiValues.Add((phiValue, newPhi));
        }
    }

    /// <summary>
    /// Finishes building all phi values.
    /// </summary>
    /// <typeparam name="TRewriter">The rewriter type.</typeparam>
    /// <param name="rewriter">The method rewriter to use.</param>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public readonly void Finish<TRewriter>(TRewriter rewriter)
        where TRewriter : IMethodPhiRewriter
    {
        foreach (var (phiValue, phiBuilder) in _phiValues)
        {
            // Check if the old phi was superseded by a later transformation
            // (e.g., IfConversion.ConvertPhi replaces phi -> predicate, or a
            // block-value converter registers a specialized phi after
            // ProcessBlock already registered phi -> phiBuilder.PhiValue).
            bool isReplaced = rewriter.TryGetReplaced(
                phiValue,
                out var actualReplacement);
            if (isReplaced
                && actualReplacement is not null
                && actualReplacement != phiBuilder.PhiValue)
            {
                // Operands rewritten before the supersede may already have
                // captured the placeholder — sealed operand lists cannot be
                // retargeted. Sealing it empty would leave those references
                // pointing at a phi that is not a block member (undeclared
                // temporaries in emitted code). Wire it with the resolved
                // arguments instead so it remains a valid member; the
                // replacement phi is emitted on its own as well.
            }

            // Remap targets — set demand context to the phi's block
            // so side-effect values aren't orphaned by nested isolation.
            rewriter.BeginPhiWiring(phiBuilder.PhiValue.BasicBlock);
            for (int i = 0; i < phiValue.Sources.Count; ++i)
            {
                var source = rewriter.Rewrite(phiValue.Sources[i]);
                var value = rewriter.Rewrite(phiValue.Arguments[i]);

                // Skip sources that resolve to blocks that are neither
                // current-gen nor members of the old method (e.g., blocks
                // orphaned by an earlier transform): they are not part of
                // the new CFG, so the edge is dead. Adding one would record
                // a phi use on a block absent from the dominator tree and
                // crash CodePlacement.
                if (source is BasicBlock newSource &&
                    (newSource.Generation == rewriter.Generation ||
                        (rewriter is IMethodRewriter methodRewriter &&
                            newSource.Method == methodRewriter.OldMethod)) &&
                    value is Value newValue)
                {
                    // The resolved argument's type may differ from the
                    // placeholder's declared type (e.g., a converter
                    // specialized the argument to a different address space
                    // than the placeholder was created with) — reconcile it
                    // before AddArgument's type check.
                    if (!newValue.Type.Equals(phiBuilder.Type))
                        newValue = rewriter.ReconcilePhiArgument(
                            phiBuilder.PhiValue, newValue);
                    if (newValue is not null &&
                        newValue.Type.Equals(phiBuilder.Type))
                    {
                        phiBuilder.AddArgument(newSource, newValue);
                    }
                }
            }
            rewriter.EndPhiWiring();

            phiBuilder.Seal();
        }
    }
}
