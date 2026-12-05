package sk.ainet.research.barron2026

import sk.ainet.research.kit.RunContext
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The experiment runs on every target and returns its records. This test does not say what the
 * numbers should be: the experiment measures a defect, and whether it is there depends on the
 * SKaiNET version the study is built with.
 *
 * The lines it prints, `RESULT {…}`, are the records of this target.
 */
class E01WorkedExamplesTest {

    @Test
    fun the_experiment_returns_a_record_for_every_case() {
        val records = E01WorkedExamples.run(RunContext())
        records.forEach { println("RESULT " + it.toJsonLine()) }

        assertEquals(
            listOf(
                "log_softmax", "softmax", "log_softmax_sum_gradient", "softmax_first_entry_gradient",
                "cross_entropy_loss", "cross_entropy_gradient",
                "soft_target_cross_entropy_gradient_near", "soft_target_cross_entropy_gradient_equal",
            ),
            records.map { it.case },
        )
        for (record in records) {
            val measured = record.values.getValue("measured") as FloatArray
            assertTrue(measured.isNotEmpty() && measured.all { it.isFinite() }, "${record.case}: ${measured.toList()}")
            assertEquals("fp32", record.floatType)
        }
        // The values that do not depend on the defect: the small entries of log_softmax are −18.
        val logSoftmax = records.first { it.case == "log_softmax" }.values.getValue("measured") as FloatArray
        assertEquals(-18f, logSoftmax[1])
        assertEquals(-18f, logSoftmax[2])
    }
}
