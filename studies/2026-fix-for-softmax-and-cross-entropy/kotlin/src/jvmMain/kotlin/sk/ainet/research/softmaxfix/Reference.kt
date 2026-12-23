package sk.ainet.research.softmaxfix

import sk.ainet.research.kit.ResultRecord
import sk.ainet.research.oracle.BigMath
import sk.ainet.research.oracle.SoftmaxOracle
import java.math.BigDecimal
import java.math.MathContext
import kotlin.math.abs

/**
 * Adds to a record what only the JVM computes: the value of the high-precision reference for the
 * same float32 inputs, the error, and whether a defect of the paper shows.
 *
 * A record may come from this process or from a file that a test of another target printed; in
 * a file the numbers are lists. Measured float32 values are read from their bit patterns
 * (`…Bits`), which are exact on every target.
 */
object Reference {

    /** A float32 computation that is right is within this relative error of the reference. */
    const val REPRODUCED: Double = 1e-4

    private val division = MathContext.DECIMAL64

    fun enrich(record: ResultRecord): ResultRecord = when (record.experiment) {
        E01WorkedExamples.id -> workedExample(record)
        E02MarginSweep.id -> marginSweep(record)
        E04CompiledPath.ID -> if (record.case.endsWith("by_logit_size")) logitSize(record) else compiledSweep(record)
        E13LogitSize.id -> logitSize(record)
        E14Compiler.ID -> marginSweep(record)
        E03EdgeCases.id -> edgeCase(record)
        E05LossVariants.id -> lossVariant(record)
        else -> record
    }

    // ---------------------------------------------------------------- reading a record

    /** The float32 values stored under [name], from their bit patterns. */
    fun floats(record: ResultRecord, name: String): FloatArray = when (val bits = record.values[name + "Bits"]) {
        is IntArray -> FloatArray(bits.size) { Float.fromBits(bits[it]) }
        is List<*> -> FloatArray(bits.size) { Float.fromBits((bits[it] as Number).toInt()) }
        else -> error("${record.experiment} ${record.case}: no bit patterns '${name}Bits'")
    }

    /** Numbers that are exact as written (small integers, multiples of 0.25): a float array or a list. */
    private fun plainFloats(record: ResultRecord, name: String): FloatArray = when (val value = record.values[name]) {
        is FloatArray -> value
        is List<*> -> FloatArray(value.size) { (value[it] as Number).toFloat() }
        else -> error("${record.experiment} ${record.case}: no numbers '$name'")
    }

    private fun exact(values: FloatArray): List<BigDecimal> = values.map { BigMath.exact(it) }

    private fun relativeError(measured: Float, expected: BigDecimal): Double =
        BigDecimal(measured.toDouble()).subtract(expected).abs().divide(expected.abs(), division).toDouble()

    /** The label of a defect; see the KDoc of [workedExample]. */
    private fun defect(softTarget: Boolean, collapsed: Boolean, wrong: Boolean): String? = when {
        !wrong -> null
        softTarget -> "cancellation"
        collapsed -> "collapse"
        else -> "inaccurate"
    }

    // ---------------------------------------------------------------- E01

    /**
     * - `expected`: the reference, rounded to a double.
     * - `maxRelativeError`: the largest `|measured − expected| / |expected|` over the entries with a
     *   reference that is not zero; `null` when the reference is zero everywhere.
     * - `defect`: `null` when every entry is within [REPRODUCED] of the reference. Otherwise
     *   `"cancellation"` for a case with probabilities as targets, `"collapse"` when an entry is
     *   exactly zero although its reference is not, and `"inaccurate"` for anything else.
     */
    private fun workedExample(record: ResultRecord): ResultRecord {
        // Both forms of the soft target: probabilities (the defect) and logits (the fix).
        val softTarget = record.case.startsWith("soft_target") || record.case.startsWith("distillation")
        val logits = exact(if (softTarget) floats(record, "logits") else plainFloats(record, "logits"))
        val measured = floats(record, "measured")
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
                // The gradient of a cross-entropy with p = softmax(teacher) as target is q − p,
                // which is the gradient of the divergence at temperature 1.
                SoftmaxOracle.distillation(logits, exact(plainFloats(record, "teacherLogits")), BigDecimal.ONE).second
            }
            "distillation_loss_near", "distillation_loss_equal" ->
                listOf(SoftmaxOracle.distillation(logits, exact(plainFloats(record, "teacherLogits")), BigDecimal.ONE).first)
            "distillation_gradient_near", "distillation_gradient_equal" ->
                SoftmaxOracle.distillation(logits, exact(plainFloats(record, "teacherLogits")), BigDecimal.ONE).second
            else -> error("E01 has no reference for the case '${record.case}'")
        }
        return record.copy(values = record.values + compare(measured, expected, softTarget))
    }

    private fun compare(measured: FloatArray, expected: List<BigDecimal>, softTarget: Boolean): Map<String, Any?> {
        require(expected.size == measured.size) { "${measured.size} measured, ${expected.size} expected" }
        val expectedDoubles = expected.map { it.toDouble() }
        val maxError = expected.indices.filter { expected[it].signum() != 0 }.maxOfOrNull { relativeError(measured[it], expected[it]) }
        val zeroReference = expected.all { it.signum() == 0 }
        val collapsed = expected.indices.any { measured[it] == 0f && expected[it].signum() != 0 }
        val wrong = collapsed || (zeroReference && measured.any { it != 0f }) || (maxError != null && maxError > REPRODUCED)
        return mapOf(
            "expected" to expectedDoubles,
            "maxRelativeError" to maxError,
            "largestAbsoluteError" to expected.indices.maxOf { abs(measured[it].toDouble() - expectedDoubles[it]) },
            "defect" to defect(softTarget, collapsed, wrong),
        )
    }

    // ---------------------------------------------------------------- E02

    /**
     * For the sweep, per series (`measured`, or `atTarget` and `atOther`):
     * - `margins`: the margin of every row, `g − ln 2`;
     * - `expected…`: the reference of every row;
     * - `collapseMargin`: the smallest margin at which the measured value is exactly zero while
     *   the reference is a float32 that is not zero; `null` when that never happens;
     * - `firstInaccurateMargin`: the smallest margin with a relative error above [REPRODUCED];
     * - `underflowMargin`: the smallest margin at which the reference itself rounds to zero in
     *   float32, where zero is the right answer.
     */
    private fun marginSweep(record: ResultRecord): ResultRecord {
        val gaps = plainFloats(record, "gaps")
        val rows = gaps.map { g ->
            val half = BigMath.exact(g).divide(BigDecimal(2))
            listOf(half, half.negate(), half.negate())
        }
        val margins = rows.map { SoftmaxOracle.margin(it, 0).toDouble() }
        val first = listOf(BigDecimal.ONE, BigDecimal.ZERO, BigDecimal.ZERO)

        // series name → the reference of each row
        // E14: every case is the largest entry of log-softmax, computed by a form in C.
        val case = if (record.experiment == E14Compiler.ID) "log_softmax_largest_entry" else record.case
        val series: Map<String, List<BigDecimal>> = when (case) {
            "log_softmax_largest_entry" -> mapOf("measured" to rows.map { SoftmaxOracle.logSoftmax(it)[0] })
            "cross_entropy_gradient" -> rows.map { SoftmaxOracle.crossEntropyGradient(it, 0) }.let { g ->
                mapOf("atTarget" to g.map { it[0] }, "atOther" to g.map { it[1] })
            }
            "softmax_gradient" -> rows.map { SoftmaxOracle.softmaxGradient(it, first) }.let { g ->
                mapOf("atTarget" to g.map { it[0] }, "atOther" to g.map { it[1] })
            }
            else -> error("E02 has no reference for the case '${record.case}'")
        }

        return record.copy(values = record.values + sweepAnalysis(record, margins, series))
    }

    /**
     * The fields that [marginSweep] adds, for the series of a record: series name → the reference
     * of each row.
     */
    private fun sweepAnalysis(record: ResultRecord, margins: List<Double>, series: Map<String, List<BigDecimal>>): Map<String, Any?> {
        val added = LinkedHashMap<String, Any?>()
        added["margins"] = margins
        for ((name, expected) in series) {
            val measured = floats(record, name)
            val suffix = if (name == "measured") "" else name.replaceFirstChar { it.uppercase() }
            fun firstMargin(condition: (Int) -> Boolean): Double? = expected.indices.firstOrNull(condition)?.let { margins[it] }
            // The reference as the float32 a correct computation returns.
            val asFloat = expected.map { it.toFloat() }
            added["expected$suffix"] = expected.map { it.toDouble() }
            added["collapseMargin$suffix"] = firstMargin { measured[it] == 0f && asFloat[it] != 0f }
            added["firstInaccurateMargin$suffix"] = firstMargin { asFloat[it] != 0f && relativeError(measured[it], expected[it]) > REPRODUCED }
            added["underflowMargin$suffix"] = firstMargin { asFloat[it] == 0f }
            added["notANumber$suffix"] = measured.any { it.isNaN() }
        }
        return added
    }

    // ---------------------------------------------------------------- E05

    /**
     * A loss variant over the sweep, with the fields of [marginSweep]. The reference of every
     * variant of cross-entropy is cross-entropy itself: a variant changes how it is computed, not
     * what. StableMax is another function and has its own.
     */
    private fun lossVariant(record: ResultRecord): ResultRecord {
        val variant = LossVariant.all.firstOrNull { record.case.startsWith(it.id + "_") }
            ?: error("E05 has no variant for the case '${record.case}'")
        val quantity = record.case.removePrefix(variant.id + "_")
        val rows = plainFloats(record, "gaps").map { g ->
            val half = BigMath.exact(g).divide(BigDecimal(2))
            listOf(half, half.negate(), half.negate())
        }
        val margins = rows.map { SoftmaxOracle.margin(it, 0).toDouble() }
        val references: List<Pair<BigDecimal, List<BigDecimal>>> = rows.map { row ->
            if (variant == LossVariant.StableMax) SoftmaxOracle.stableMaxCrossEntropy(row, 0)
            else SoftmaxOracle.crossEntropy(row, 0) to SoftmaxOracle.crossEntropyGradient(row, 0)
        }
        val series = when (quantity) {
            "loss" -> mapOf("measured" to references.map { it.first })
            "gradient" -> mapOf("atTarget" to references.map { it.second[0] }, "atOther" to references.map { it.second[1] })
            else -> error("E05 has no quantity '$quantity'")
        }
        return record.copy(values = record.values + mapOf("variant" to variant.id) + sweepAnalysis(record, margins, series))
    }

    // ---------------------------------------------------------------- E04

    /** The relative error a correct computation stays within, per float type: a few rounding steps of the type. */
    private val narrowTolerance = mapOf("fp32" to REPRODUCED, "fp16" to 4e-3, "bf16" to 3e-2)

    /** [value] rounded to the float type: the number a correct computation in that type returns. */
    fun roundTo(floatType: String, value: BigDecimal): Double {
        val single = value.toFloat()
        return when (floatType) {
            "fp32" -> single.toDouble()
            "fp16" -> java.lang.Float.float16ToFloat(java.lang.Float.floatToFloat16(single)).toDouble()
            "bf16" -> {
                // bf16 is the upper half of a float32: round to nearest, ties to even.
                val bits = single.toRawBits()
                Float.fromBits((bits + 0x7FFF + ((bits ushr 16) and 1)) and 0xFFFF.inv()).toDouble()
            }
            else -> error("No rounding for the float type '$floatType'")
        }
    }

    /**
     * The sweep on the compiled path, per float type: the same margins as [marginSweep], with the
     * reference rounded to the float type of the record.
     */
    private fun compiledSweep(record: ResultRecord): ResultRecord {
        // A module the compiler refused has nothing to compare: its record holds the errors.
        if (record.values.containsKey("compilerErrors")) return record
        val gaps = plainFloats(record, "gaps")
        val measured = when (val value = record.values.getValue("measured")) {
            is DoubleArray -> value
            is List<*> -> DoubleArray(value.size) { (value[it] as? Number)?.toDouble() ?: (value[it] as String).toDouble() }
            else -> error("${record.case}: no measured numbers")
        }
        val rows = gaps.map { g ->
            val half = BigMath.exact(g).divide(BigDecimal(2))
            listOf(half, half.negate(), half.negate())
        }
        val margins = rows.map { SoftmaxOracle.margin(it, 0).toDouble() }
        val expected = rows.map { SoftmaxOracle.logSoftmax(it)[0] }
        val inType = expected.map { roundTo(record.floatType, it) }
        val tolerance = narrowTolerance.getValue(record.floatType)
        fun firstMargin(condition: (Int) -> Boolean): Double? = expected.indices.firstOrNull(condition)?.let { margins[it] }
        return record.copy(
            values = record.values + mapOf(
                "margins" to margins,
                "expected" to expected.map { it.toDouble() },
                "tolerance" to tolerance,
                "collapseMargin" to firstMargin { measured[it] == 0.0 && inType[it] != 0.0 },
                "firstInaccurateMargin" to firstMargin {
                    inType[it] != 0.0 && BigDecimal(measured[it]).subtract(expected[it]).abs().divide(expected[it].abs(), division).toDouble() > tolerance
                },
                "underflowMargin" to firstMargin { inType[it] == 0.0 },
                "notANumber" to measured.any { it.isNaN() },
            ),
        )
    }

    // ---------------------------------------------------------------- E13

    /**
     * The sweep with an offset on every logit. The reference does not depend on the offset. Added
     * to the record, with one entry per offset:
     * - `offsetValues`: the offsets;
     * - `collapseMargins`: the smallest margin at which the measured value is exactly zero while
     *   the reference is a float32 that is not; `null` when that does not happen up to the
     *   largest margin of the sweep;
     * - `firstInaccurateMargins`: the smallest margin with a relative error above [REPRODUCED].
     */
    private fun logitSize(record: ResultRecord): ResultRecord {
        val offsets = plainFloats(record, "offsets")
        val gaps = plainFloats(record, "gaps")
        val measured: DoubleArray = if (record.values.containsKey("measuredBits")) {
            floats(record, "measured").let { f -> DoubleArray(f.size) { f[it].toDouble() } }
        } else {
            (record.values.getValue("measured") as? DoubleArray)
                ?: (record.values.getValue("measured") as List<*>).let { l -> DoubleArray(l.size) { (l[it] as? Number)?.toDouble() ?: (l[it] as String).toDouble() } }
        }
        val first = listOf(BigDecimal.ONE, BigDecimal.ZERO, BigDecimal.ZERO)
        // The reference of a gap, once: softmax does not see the offset.
        val byGap = gaps.distinct().associateWith { g ->
            val half = BigMath.exact(g).divide(BigDecimal(2))
            val row = listOf(half, half.negate(), half.negate())
            val value = when {
                record.case.startsWith("log_softmax") -> SoftmaxOracle.logSoftmax(row)[0]
                record.case.startsWith("cross_entropy_gradient") -> SoftmaxOracle.crossEntropyGradient(row, 0)[0]
                else -> error("E13 has no reference for the case '${record.case}'")
            }
            SoftmaxOracle.margin(row, 0).toDouble() to value
        }
        val distinctOffsets = offsets.distinct()
        fun firstMargin(offset: Float, condition: (Int, BigDecimal) -> Boolean): Double? =
            offsets.indices.filter { offsets[it] == offset }.firstOrNull { condition(it, byGap.getValue(gaps[it]).second) }
                ?.let { byGap.getValue(gaps[it]).first }
        return record.copy(
            values = record.values + mapOf(
                "offsetValues" to distinctOffsets,
                "collapseMargins" to distinctOffsets.map { c -> firstMargin(c) { i, expected -> measured[i] == 0.0 && expected.toFloat() != 0f } },
                "firstInaccurateMargins" to distinctOffsets.map { c ->
                    firstMargin(c) { i, expected ->
                        expected.toFloat() != 0f && BigDecimal(measured[i]).subtract(expected).abs().divide(expected.abs(), division).toDouble() > REPRODUCED
                    }
                },
                "largestMargin" to byGap.values.maxOf { it.first },
                "notANumber" to measured.any { it.isNaN() },
            ),
        )
    }

    // ---------------------------------------------------------------- E03

    /**
     * A logit of minus infinity is a class with the probability 0. Its reference is `−inf` for a
     * logarithm and 0 for a gradient, and the other classes are computed as if it were not there.
     * `notANumber` says whether any measured entry is not a number.
     */
    private fun edgeCase(record: ResultRecord): ResultRecord {
        val logits = floats(record, "logits")
        val measured = floats(record, "measured")
        val target = (record.values.getValue("targetClass") as Number).toInt()
        val finite = logits.indices.filter { logits[it].isFinite() }
        require(target in finite) { "${record.case}: the target has a logit of minus infinity" }
        val sub = finite.map { BigMath.exact(logits[it]) }
        val subTarget = finite.indexOf(target)

        val isLoss = record.case.startsWith("cross_entropy_loss")
        val isGradient = record.case.startsWith("cross_entropy_gradient")
        val subExpected: List<BigDecimal> = when {
            isLoss -> listOf(SoftmaxOracle.crossEntropy(sub, subTarget))
            isGradient -> SoftmaxOracle.crossEntropyGradient(sub, subTarget)
            else -> SoftmaxOracle.logSoftmax(sub)
        }
        // Back to the positions of all classes; null marks a class at minus infinity.
        val expected: List<BigDecimal?> = if (isLoss) subExpected else logits.indices.map { k -> finite.indexOf(k).takeIf { it >= 0 }?.let { subExpected[it] } }
        val absent = if (isGradient) 0.0 else Double.NEGATIVE_INFINITY

        val notANumber = measured.any { it.isNaN() }
        val absentRight = expected.indices.all { expected[it] != null || measured[it].toDouble() == absent }
        val present = expected.indices.filter { expected[it] != null }
        val maxError = present.filter { expected[it]!!.signum() != 0 && measured[it].isFinite() }
            .maxOfOrNull { relativeError(measured[it], expected[it]!!) }
        val collapsed = present.any { measured[it] == 0f && expected[it]!!.toFloat() != 0f }
        val wrong = notANumber || !absentRight || collapsed || (maxError != null && maxError > REPRODUCED) ||
            present.any { expected[it]!!.signum() == 0 && measured[it] != 0f }
        return record.copy(
            values = record.values + mapOf(
                "expected" to expected.map { it?.toDouble() ?: absent },
                "maxRelativeError" to maxError,
                "notANumber" to notANumber,
                "defect" to if (notANumber) "not a number" else defect(softTarget = false, collapsed = collapsed, wrong = wrong),
            ),
        )
    }
}
