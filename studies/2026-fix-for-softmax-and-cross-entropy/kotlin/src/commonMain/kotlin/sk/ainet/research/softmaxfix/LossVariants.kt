package sk.ainet.research.softmaxfix

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.loss.CrossEntropyLoss
import sk.ainet.lang.nn.loss.Loss
import sk.ainet.lang.nn.loss.Reduction
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32

/**
 * The losses that Section 6 of the paper compares, for logits `[N, C]` in FP32 and class indices
 * `[N]` in Int32, as study code.
 *
 * Except for [Skainet] and [StableMax], a variant writes out its value and its gradient, and sets
 * the gradient with `stopGradient`: per row, `value + Σ g·z − stopGradient(Σ g·z)` with `g` and
 * `value` constants for the backward pass. What the tape would derive from the value does not
 * matter, so each variant has exactly the gradient its definition gives, also where that gradient
 * is wrong.
 *
 * The largest logit of a row, by which the logits are shifted, and the one-hot of the targets are
 * read on the host, as `CrossEntropyLoss` of SKaiNET builds its one-hot.
 */
sealed class LossVariant(
    /** The name of the variant in a record. */
    val id: String,
    /** The name of the variant in a table. */
    val title: String,
) : Loss {

    final override fun <T : DType, V> forward(
        preds: Tensor<T, V>,
        targets: Tensor<out DType, *>,
        ctx: ExecutionContext,
        reduction: Reduction,
    ): Tensor<T, V> {
        require(preds.dtype == FP32::class) { "$title: the logits are FP32, got ${preds.dtype}" }
        require(preds.rank == 2) { "$title: the logits are [N, C], got rank ${preds.rank}" }
        require(targets.dtype == Int32::class && targets.rank == 1 && targets.shape[0] == preds.shape[0]) {
            "$title: the targets are [N] class indices in Int32"
        }
        @Suppress("UNCHECKED_CAST")
        val indices = targets as Tensor<Int32, Int>
        val perRow = perRow(preds, indices, oneHot(preds, indices, ctx), ctx)
        val ops = preds.ops
        return when (reduction) {
            Reduction.NONE -> perRow
            Reduction.SUM -> ops.sum(perRow, null)
            Reduction.MEAN -> ops.mean(perRow, null)
        }
    }

    /** The loss of every row, `[N]`. [oneHot] is 1 at the target of a row and 0 elsewhere. */
    protected abstract fun <T : DType, V> perRow(
        z: Tensor<T, V>,
        targets: Tensor<Int32, Int>,
        oneHot: Tensor<T, V>,
        ctx: ExecutionContext,
    ): Tensor<T, V>

    /**
     * Standard cross-entropy, as `optax.softmax_cross_entropy` with automatic differentiation:
     * the value `−log_softmax(z)_t` with `log_softmax = (z − c) − log Σ e^{z − c}`, `c` the largest
     * logit, and the gradient `softmax(z) − onehot`. Both defects of the paper: the entry at the
     * target is `q_t − 1`, which is zero once `q_t` rounds to 1.
     */
    data object Standard : LossVariant("standard", "standard") {
        override fun <T : DType, V> perRow(z: Tensor<T, V>, targets: Tensor<Int32, Int>, oneHot: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> {
            val (value, gradient) = standard(z, oneHot, ctx)
            return withGradient(z, value, gradient)
        }
    }

    /**
     * The standard form with a uniform zero-sum projection of its gradient, `g − mean(g)`
     * (Liu et al. 2026, "subtract the mean logit gradient"). The value is that of [Standard].
     */
    data object UniformProjection : LossVariant("uniform_projection", "uniform projection") {
        override fun <T : DType, V> perRow(z: Tensor<T, V>, targets: Tensor<Int32, Int>, oneHot: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> {
            val (value, gradient) = standard(z, oneHot, ctx)
            val ops = z.ops
            return withGradient(z, value, ops.subtract(gradient, ops.unsqueeze(ops.mean(gradient, 1), 1)))
        }
    }

    /**
     * The fixed cross-entropy of the paper (Section 2, Eq. 6-7). With the margin
     * `m = z_t − LSE_{j≠t}(z_j)`, the value is `softplus(−m)`. The gradient at another class is
     * `q_j = e^{z_j − z_t − softplus(−m)}`, and at the target minus the sum of the others.
     */
    data object Fixed : LossVariant("fixed", "fixed (paper)") {
        override fun <T : DType, V> perRow(z: Tensor<T, V>, targets: Tensor<Int32, Int>, oneHot: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> {
            val ops = z.ops
            val others = ops.rsubScalar(1f, oneHot)
            val atTarget = rowSum(ops.multiply(oneHot, z)) // exact: one entry times 1, the others times 0
            val largestOther = rowMax(z, oneHot, ctx) // [N, 1]
            // The clamp keeps the target's own entry, which the mask removes, from overflowing.
            val shiftedOthers = ops.multiply(others, ops.exp(ops.clamp(ops.subtract(z, largestOther), -Float.MAX_VALUE, 0f)))
            val minusMargin = ops.subtract(ops.add(largestOther, ops.log(rowSum(shiftedOthers))), atTarget) // −m, [N, 1]
            // softplus(x) = max(x, 0) + log1p(e^{−|x|})
            val softplus = ops.add(ops.relu(minusMargin), ops.log1p(ops.exp(ops.mulScalar(ops.abs(minusMargin), -1f))))
            val exponent = ops.clamp(ops.subtract(ops.subtract(z, atTarget), softplus), -Float.MAX_VALUE, 0f)
            val gradientOthers = ops.multiply(others, ops.exp(exponent))
            val gradient = ops.subtract(gradientOthers, ops.multiply(oneHot, rowSum(gradientOthers)))
            return withGradient(z, ops.sum(softplus, 1), gradient)
        }
    }

    /**
     * `CrossEntropyLoss` of SKaiNET, as it is in the version the study runs with. From 0.68.0 it
     * corrects the backward rule of log-softmax, `g − q Σ g`, instead of the loss.
     */
    data object Skainet : LossVariant("skainet", "SKaiNET") {
        override fun <T : DType, V> perRow(z: Tensor<T, V>, targets: Tensor<Int32, Int>, oneHot: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
            CrossEntropyLoss().forward(z, targets, ctx, Reduction.NONE)
    }

    /**
     * Cross-entropy over StableMax (Prieto et al. 2025): `s(x) = x + 1` for `x ≥ 0` and
     * `1 / (1 − x)` for `x < 0` in place of the exponential, the value
     * `−log(s(z_t) / Σ_j s(z_j))`. Its gradient is the one the tape derives. It is a different
     * function from cross-entropy, so its reference is its own.
     */
    data object StableMax : LossVariant("stablemax", "StableMax") {
        override fun <T : DType, V> perRow(z: Tensor<T, V>, targets: Tensor<Int32, Int>, oneHot: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> {
            val ops = z.ops
            val nonNegative = ops.ge(z, 0f)
            val nonPositivePart = ops.mulScalar(ops.relu(ops.mulScalar(z, -1f)), -1f) // min(z, 0)
            // Each branch is finite everywhere; the mask picks one. At 0 the slope is that of x + 1.
            val s = ops.add(
                ops.multiply(nonNegative, ops.addScalar(z, 1f)),
                ops.multiply(ops.rsubScalar(1f, nonNegative), ops.rdivScalar(1f, ops.rsubScalar(1f, nonPositivePart))),
            )
            return ops.subtract(ops.log(ops.sum(s, 1)), ops.log(ops.sum(ops.multiply(oneHot, s), 1)))
        }
    }

    companion object {
        /** Every variant, in the order of the tables. */
        val all: List<LossVariant> = listOf(Standard, Fixed, Skainet, UniformProjection, StableMax)
    }
}

/** `[N, C]` → `[N, 1]`: the sum over the classes. */
private fun <T : DType, V> rowSum(x: Tensor<T, V>): Tensor<T, V> = x.ops.unsqueeze(x.ops.sum(x, 1), 1)

/** A constant `[N, C]` (or `[N, 1]` with [columns] 1) of the dtype of [like]. */
private fun <T : DType, V> constant(like: Tensor<T, V>, ctx: ExecutionContext, columns: Int, value: (Int, Int) -> Float): Tensor<T, V> {
    val shape = sk.ainet.lang.tensor.Shape(like.shape[0], columns)
    val data = ctx.tensorDataFactory.init<T, V>(shape, like.dtype) { index ->
        @Suppress("UNCHECKED_CAST")
        value(index[0], index[1]) as V
    }
    return ctx.fromData(data, like.dtype)
}

private fun <T : DType, V> oneHot(z: Tensor<T, V>, targets: Tensor<Int32, Int>, ctx: ExecutionContext): Tensor<T, V> {
    val classes = z.shape[1]
    val rows = IntArray(z.shape[0]) { row ->
        (targets.data.get(row) as Int).also { require(it in 0 until classes) { "Target $it out of range [0, $classes)" } }
    }
    return constant(z, ctx, classes) { row, k -> if (k == rows[row]) 1f else 0f }
}

/**
 * The largest logit of every row, `[N, 1]`, a constant. With [exclude], the largest of the entries
 * where it is 0.
 */
private fun <T : DType, V> rowMax(z: Tensor<T, V>, exclude: Tensor<T, V>?, ctx: ExecutionContext): Tensor<T, V> {
    val classes = z.shape[1]
    val largest = FloatArray(z.shape[0]) { row ->
        (0 until classes).filter { exclude == null || exclude.data.get(row, it) as Float == 0f }
            .maxOf { z.data.get(row, it) as Float }
    }
    return constant(z, ctx, 1) { row, _ -> largest[row] }
}

/** [rowMax] over every entry. */
private fun <T : DType, V> rowMax(z: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> = rowMax(z, null, ctx)

/** The value and the gradient of standard cross-entropy, per row `[N]` and `[N, C]`. */
private fun <T : DType, V> standard(z: Tensor<T, V>, oneHot: Tensor<T, V>, ctx: ExecutionContext): Pair<Tensor<T, V>, Tensor<T, V>> {
    val ops = z.ops
    val shifted = ops.subtract(z, rowMax(z, ctx))
    val exponentials = ops.exp(shifted)
    val sum = rowSum(exponentials)
    val logSoftmax = ops.subtract(shifted, ops.log(sum))
    val value = ops.mulScalar(ops.sum(ops.multiply(oneHot, logSoftmax), 1), -1f)
    val gradient = ops.subtract(ops.divide(exponentials, sum), oneHot)
    return value to gradient
}

/**
 * Per row `[N]`: [value] with [gradient] as its gradient with respect to [z]. Both are cut from the
 * tape; `linear − stopGradient(linear)` is exactly 0 and has the gradient that was asked for.
 */
private fun <T : DType, V> withGradient(z: Tensor<T, V>, value: Tensor<T, V>, gradient: Tensor<T, V>): Tensor<T, V> {
    val ops = z.ops
    val linear = ops.sum(ops.multiply(ops.stopGradient(gradient), z), 1)
    return ops.add(ops.stopGradient(value), ops.subtract(linear, ops.stopGradient(linear)))
}
