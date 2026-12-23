package sk.ainet.research.softmaxfix

import sk.ainet.research.kit.RunContext
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Runs the unit-level experiments on the target of this test and prints their records, one per
 * line, as `RESULT {…}`. The Gradle task `collect` writes those lines to `results/`.
 *
 * The test does not say what the numbers should be: the experiments measure a defect, and
 * whether it is there depends on the SKaiNET version the study is built with and on the target.
 * It checks that every experiment returns its records.
 */
class UnitLevelExperimentsTest {

    @Test
    fun every_unit_level_experiment_returns_its_records() {
        val context = RunContext()
        for (experiment in unitLevelExperiments) {
            val records = experiment.run(context)
            records.forEach { println("RESULT " + it.toJsonLine()) }
            assertTrue(records.isNotEmpty(), "${experiment.id} returned no record")
            assertTrue(records.all { it.experiment == experiment.id && it.target == context.target })
            assertEquals(records.size, records.map { it.case }.toSet().size, "${experiment.id}: a case name is used twice")
        }
    }

    @Test
    fun the_worked_examples_have_their_cases() {
        val records = E01WorkedExamples.run(RunContext())
        assertEquals(
            listOf(
                "log_softmax", "softmax", "log_softmax_sum_gradient", "softmax_first_entry_gradient",
                "cross_entropy_loss", "cross_entropy_gradient",
                "soft_target_cross_entropy_gradient_near", "soft_target_cross_entropy_gradient_equal",
                "distillation_loss_near", "distillation_gradient_near",
                "distillation_loss_equal", "distillation_gradient_equal",
            ),
            records.map { it.case },
        )
        // The values that do not depend on the defect: the small entries of log_softmax are −18.
        val logSoftmax = records.first { it.case == "log_softmax" }.values.getValue("measured") as FloatArray
        assertEquals(-18f, logSoftmax[1])
        assertEquals(-18f, logSoftmax[2])
    }

    @Test
    fun the_sweep_has_exact_logits() {
        assertEquals(199, E02MarginSweep.gaps.size)
        assertEquals(1f, E02MarginSweep.gaps.first())
        assertEquals(100f, E02MarginSweep.gaps.last())
        val logits = E02MarginSweep.logits()
        assertEquals(listOf(0.5f, -0.5f, -0.5f), logits.take(3))
        assertEquals(listOf(50f, -50f, -50f), logits.takeLast(3))
    }

    @Test
    fun the_loss_variants_have_their_cases() {
        val records = E05LossVariants.run(RunContext())
        assertEquals(
            LossVariant.all.flatMap { listOf("${it.id}_loss", "${it.id}_gradient") },
            records.map { it.case },
        )
        // At the smallest gap the variants of cross-entropy agree with each other to rounding.
        val atTarget = LossVariant.all.filter { it != LossVariant.StableMax }.map { variant ->
            (records.first { it.case == "${variant.id}_gradient" }.values.getValue("atTarget") as FloatArray)[0]
        }
        assertTrue(atTarget.all { kotlin.math.abs(it - atTarget[0]) <= 1e-6f }, "gradients at the target: $atTarget")
    }
}
