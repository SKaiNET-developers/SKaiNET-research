package sk.ainet.research.kit

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class StatsTest {

    @Test
    fun mean_and_sample_deviation() {
        val result = listOf(94.0, 100.0, 97.0, 91.0, 98.0).meanStd()
        assertEquals(96.0, result.mean)
        assertTrue(abs(result.std - 3.5355339059327378) < 1e-12, "std ${result.std}")
        assertEquals(5, result.count)
    }

    @Test
    fun one_value_has_no_deviation_and_none_has_no_mean() {
        assertEquals(MeanStd(3.0, 0.0, 1), listOf(3.0).meanStd())
        assertFailsWith<IllegalArgumentException> { emptyList<Double>().meanStd() }
    }

    @Test
    fun seeds_are_the_same_in_every_run() {
        assertEquals(listOf(20261205L, 20261206L, 20261207L), seeds(3))
        assertEquals(seeds(5), RunContext().seeds)
    }
}
