package sk.ainet.research.barron2026

import sk.ainet.research.kit.ResultRecord
import sk.ainet.research.oracle.BigMath
import sk.ainet.research.oracle.SoftmaxOracle
import java.math.BigDecimal
import kotlin.math.abs

/**
 * Adds to a record of [E01WorkedExamples] what only the JVM computes: the value of the
 * high-precision reference for the same float32 inputs, the largest relative error, and whether
 * the defect of the paper shows.
 *
 * - `expected`: the reference, rounded to a double.
 * - `maxRelativeError`: the largest `|measured − expected| / |expected|` over the entries with a
 *   reference that is not zero; `null` when the reference is zero everywhere.
 * - `defect`: `null` when every entry is within [REPRODUCED] of the reference. Otherwise
 *   `"cancellation"` for a case with probabilities as targets, `"collapse"` when an entry is
 *   exactly zero although its reference is not, and `"inaccurate"` for anything else.
 */
object Reference {

    /** A float32 computation that is right is within this relative error of the reference. */
    const val REPRODUCED: Double = 1e-4

    fun enrich(record: ResultRecord): ResultRecord {
        if (record.experiment != E01WorkedExamples.id) return record
        val logits = (record.values.getValue("logits") as FloatArray).map { BigMath.exact(it) }
        val measured = record.values.getValue("measured") as FloatArray
        val first = listOf(BigDecimal.ONE, BigDecimal.ZERO, BigDecimal.ZERO)
        val ones = List(logits.size) { BigDecimal.ONE }

        val expected: List<BigDecimal> = when (record.case) {
            "log_softmax" -> SoftmaxOracle.logSoftmax(logits)
            "softmax" -> SoftmaxOracle.softmax(logits)
            "log_softmax_sum_gradient" -> SoftmaxOracle.logSoftmaxGradient(logits, ones)
            "softmax_first_entry_gradient" -> SoftmaxOracle.softmaxGradient(logits, first)
            "cross_entropy_loss" -> listOf(SoftmaxOracle.crossEntropy(logits, E01WorkedExamples.COLLAPSE_TARGET))
            "cross_entropy_gradient" -> SoftmaxOracle.crossEntropyGradient(logits, E01WorkedExamples.COLLAPSE_TARGET)
            "soft_target_cross_entropy_gradient_near", "soft_target_cross_entropy_gradient_equal" -> {
                val teacher = (record.values.getValue("teacherLogits") as FloatArray).map { BigMath.exact(it) }
                // The gradient of a cross-entropy with p = softmax(teacher) as target is q − p,
                // which is the gradient of the divergence at temperature 1.
                SoftmaxOracle.distillation(logits, teacher, BigDecimal.ONE).second
            }
            else -> error("E01 has no reference for the case '${record.case}'")
        }
        require(expected.size == measured.size) { "${record.case}: ${measured.size} measured, ${expected.size} expected" }

        val expectedDoubles = expected.map { it.toDouble() }
        val errors = expected.indices.filter { expected[it].signum() != 0 }.map { k ->
            BigDecimal(measured[k].toDouble()).subtract(expected[k]).abs().divide(expected[k].abs(), java.math.MathContext.DECIMAL64).toDouble()
        }
        val maxError = errors.maxOrNull()
        val zeroReference = expected.all { it.signum() == 0 }
        // Collapse: an entry that should be a small number is exactly zero.
        val collapsed = expected.indices.any { measured[it] == 0f && expected[it].signum() != 0 }
        val softTarget = record.case.startsWith("soft_target")
        val wrong = collapsed || (zeroReference && measured.any { it != 0f }) || (maxError != null && maxError > REPRODUCED)
        // The two defects are told apart by the case: targets that are probabilities show
        // cancellation, everything else collapse.
        val defect = when {
            !wrong -> null
            softTarget -> "cancellation"
            collapsed -> "collapse"
            else -> "inaccurate"
        }
        return record.copy(
            values = record.values + mapOf(
                "expected" to expectedDoubles,
                "maxRelativeError" to maxError,
                "largestAbsoluteError" to expected.indices.maxOf { abs(measured[it].toDouble() - expectedDoubles[it]) },
                "defect" to defect,
            ),
        )
    }
}
