package sk.ainet.research.softmaxfix

import sk.ainet.lang.nn.loss.CrossEntropyLoss
import sk.ainet.lang.nn.loss.DistillationLoss
import sk.ainet.lang.nn.loss.Reduction
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.research.kit.Experiment
import sk.ainet.research.kit.ResultRecord
import sk.ainet.research.kit.RunContext
import sk.ainet.research.kit.bits

/**
 * The two worked examples of the paper (Sections 2 and 3), computed by SKaiNET in FP32.
 *
 * Softmax collapse: logits `(9, −9, −9)` with target 0, a margin of 17.3, above the FP32 cliff of
 * 16.6. Softmax cancellation: a student at `(2, 1, 0) + (−1e-7, 1e-7, 0)` and at `(2, 1, 0)`
 * against a teacher at `(2, 1, 0)`, with the teacher's probabilities as targets; and the fix of the
 * second defect, `DistillationLoss`, which takes the teacher's logits (SKaiNET 0.68.0 and later).
 *
 * A record holds what was computed. The JVM runner adds the value of the high-precision
 * reference and the error.
 */
object E01WorkedExamples : Experiment {
    override val id: String = "E01"
    override val title: String = "The worked examples of softmax collapse and softmax cancellation, in FP32"
    override val mapsTo: String = "Sections 2 and 3 (code listings and the values printed beside them)"

    val collapseLogits: FloatArray = floatArrayOf(9f, -9f, -9f)
    const val COLLAPSE_TARGET: Int = 0
    val teacherLogits: FloatArray = floatArrayOf(2f, 1f, 0f)
    val studentNearLogits: FloatArray = floatArrayOf(2f - 1e-7f, 1f + 1e-7f, 0f)

    override fun run(context: RunContext): List<ResultRecord> {
        fun record(case: String, values: Map<String, Any?>) =
            ResultRecord(experiment = id, case = case, target = context.target, floatType = "fp32", values = values)

        val records = mutableListOf<ResultRecord>()

        // Softmax collapse.
        val logSoftmax = differentiate(collapseLogits) { x -> x.ops.logSoftmax(x, 1) }
        val forwardContext = recordingContext()
        val x = forwardContext.fromFloatArray<FP32, Float>(Shape(1, 3), FP32::class, collapseLogits.copyOf())
        records += record("log_softmax", mapOf("logits" to collapseLogits) + measured(x.ops.logSoftmax(x, 1).floats()))
        records += record("softmax", mapOf("logits" to collapseLogits) + measured(x.ops.softmax(x, 1).floats()))
        // The gradient of the sum of log_softmax is not one of the paper's numbers; it is kept as a
        // check that the tape runs: every row of that Jacobian sums to zero, so the result is small.
        records += record("log_softmax_sum_gradient", mapOf("logits" to collapseLogits) + measured(logSoftmax.gradient))

        val softmaxFirst = differentiate(collapseLogits) { logits ->
            val q = logits.ops.softmax(logits, 1)
            val first = fromFloatArray<FP32, Float>(Shape(1, 3), FP32::class, floatArrayOf(1f, 0f, 0f))
            q.ops.multiply(q, first)
        }
        records += record("softmax_first_entry_gradient", mapOf("logits" to collapseLogits) + measured(softmaxFirst.gradient))

        val crossEntropy = differentiate(collapseLogits) { logits ->
            val target = fromIntArray<Int32, Int>(Shape(1), Int32::class, intArrayOf(COLLAPSE_TARGET))
            CrossEntropyLoss().forward(logits, target, this, Reduction.SUM)
        }
        records += record(
            "cross_entropy_loss",
            mapOf("logits" to collapseLogits, "targetClass" to COLLAPSE_TARGET) + measured(crossEntropy.value),
        )
        records += record(
            "cross_entropy_gradient",
            mapOf("logits" to collapseLogits, "targetClass" to COLLAPSE_TARGET) + measured(crossEntropy.gradient),
        )

        // Softmax cancellation: cross-entropy with the probabilities of the teacher as targets.
        for ((case, student) in listOf("near" to studentNearLogits, "equal" to teacherLogits)) {
            val soft = differentiate(student) { logits ->
                val teacher = fromFloatArray<FP32, Float>(Shape(1, 3), FP32::class, teacherLogits.copyOf())
                val probabilities = teacher.ops.softmax(teacher, 1)
                CrossEntropyLoss().forward(logits, probabilities, this, Reduction.SUM)
            }
            records += record(
                "soft_target_cross_entropy_gradient_$case",
                mapOf("logits" to student, "logitsBits" to student.bits(), "teacherLogits" to teacherLogits) + measured(soft.gradient),
            )
        }

        // The fix of softmax cancellation: the teacher as logits, at temperature 1.
        for ((case, student) in listOf("near" to studentNearLogits, "equal" to teacherLogits)) {
            val distillation = differentiate(student) { logits ->
                val teacher = fromFloatArray<FP32, Float>(Shape(1, 3), FP32::class, teacherLogits.copyOf())
                DistillationLoss().forward(logits, teacher, this, Reduction.SUM)
            }
            val inputs = mapOf("logits" to student, "logitsBits" to student.bits(), "teacherLogits" to teacherLogits)
            records += record("distillation_loss_$case", inputs + measured(distillation.value))
            records += record("distillation_gradient_$case", inputs + measured(distillation.gradient))
        }
        return records
    }
}
