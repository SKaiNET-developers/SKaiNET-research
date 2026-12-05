package sk.ainet.research.kit

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class JsonTest {

    @Test
    fun a_record_is_one_line_with_the_identifying_fields_first() {
        val record = ResultRecord(
            experiment = "E01", case = "worked example", target = "jvm", floatType = "fp32",
            values = mapOf("input" to listOf(9, -9, -9), "exact" to true, "note" to null),
        )
        assertEquals(
            """{"experiment":"E01","case":"worked example","target":"jvm","floatType":"fp32","seed":null,""" +
                """"input":[9,-9,-9],"exact":true,"note":null}""",
            record.toJsonLine(),
        )
    }

    @Test
    fun a_number_has_one_spelling_on_every_target() {
        assertEquals("2", Json.normaliseNumber("2.0"))
        assertEquals("2", Json.normaliseNumber("2"))
        assertEquals("1e-8", Json.normaliseNumber("1.0E-8"))
        assertEquals("1e-8", Json.normaliseNumber("1e-8"))
        assertEquals("3.046e-8", Json.normaliseNumber("3.046E-8"))
        assertEquals("1e21", Json.normaliseNumber("1e+21"))
        assertEquals("-18", Json.normaliseNumber("-18.0"))
        assertEquals("0", Json.normaliseNumber("-0.0"))
        assertEquals("0.5", Json.normaliseNumber("0.50"))
        // Whole numbers and small fractions through the encoder itself.
        assertEquals("[2,-18,0.5]", Json.encode(listOf(2.0, -18.0f, 0.5)))
    }

    @Test
    fun values_that_are_not_json_numbers_are_strings() {
        assertEquals("""["NaN","Infinity","-Infinity"]""", Json.encode(listOf(Double.NaN, Float.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY)))
    }

    @Test
    fun strings_are_escaped() {
        assertEquals(""""a \"b\"\\\n\t"""", Json.encode("a \"b\"\\\n\t"))
    }

    @Test
    fun a_value_may_not_shadow_an_identifying_field() {
        assertFailsWith<IllegalArgumentException> {
            ResultRecord("E01", "c", "jvm", "fp32", values = mapOf("seed" to 3))
        }
    }

    @Test
    fun the_target_has_a_name() {
        assertEquals(true, currentTarget in setOf("jvm", "js", "wasmJs", "macosArm64", "iosSimulatorArm64", "linuxX64"), currentTarget)
    }

    @Test
    fun the_bits_of_a_float_survive_a_round_trip() {
        val values = floatArrayOf(0f, -0f, 1.5229979e-8f, -18f, Float.MIN_VALUE, Float.POSITIVE_INFINITY)
        assertEquals(values.toList(), values.bits().floats().toList())
        assertEquals(0x3f800000, floatArrayOf(1f).bits().single())
        assertEquals(true, floatArrayOf(Float.NaN).bits().floats().single().isNaN())
    }
}
